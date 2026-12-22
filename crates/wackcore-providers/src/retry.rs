//! Retrying a request that failed for a reason that may pass.
//!
//! Backoff follows a progressive schedule (1s, 3s, 8s, 16s, 30s, capped at 60s) with ±25%
//! randomized jitter (`[0.75 * base, 1.25 * base]`) so parallel sub-agents hitting a rate limit
//! or gateway timeout at the same time do not wake up on the same millisecond and stampede the
//! endpoint again.

use std::{
    collections::hash_map::RandomState,
    hash::{BuildHasher, Hasher},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use crate::{Answer, Arrivals, Delta, DeltaSink, Details, Extras, LlmError, Provider, Request, Response};

/// Total attempts before giving up: one initial request plus five automatic retries.
pub const MAX_ATTEMPTS: u32 = 6;
const LONGEST_WAIT: Duration = Duration::from_secs(60);
const RETRY_AFTER_JITTER_MS: u64 = 250;
/// Progressive base delays in seconds after failed attempts 1, 2, 3, 4, 5…
const BACKOFF_SECS: [u64; 5] = [1, 3, 8, 16, 30];

/// Told to the caller before each wait, so the user can see why nothing is happening.
#[derive(Clone, Debug, PartialEq)]
pub struct RetryNotice {
    /// The attempt about to be made, counting the first as 1 (so the first retry is 2).
    pub attempt: u32,
    /// Total attempts that will be made before giving up (initial + retries).
    pub max_attempts: u32,
    pub wait: Duration,
    pub reason: String,
}

/// Computes the backoff wait after `failed_attempt` (1-based), honoring a server's `Retry-After`
/// hint when present and spreading parallel callers with jitter.
pub fn next_wait(failed_attempt: u32, retry_after: Option<Duration>) -> Duration {
    let unit = jitter_unit();
    match retry_after {
        Some(hint) => retry_after_with_jitter(hint, unit),
        None => backoff_with_jitter(failed_attempt, unit),
    }
}

/// Sends `request`, trying again after rate limits, provider failures, gateway timeouts and
/// dropped connections.
///
/// A request that already delivered text or tool input is not retried here: callers that want
/// mid-stream recovery (like an agent's turn loop) coordinate attempt reset/continuation
/// themselves using [`next_wait`].
pub async fn stream_with_retry(
    provider: &dyn Provider,
    request: &Request,
    deltas: DeltaSink<'_>,
    notify: &(dyn Fn(RetryNotice) + Send + Sync),
) -> Result<Response, LlmError> {
    stream_with_retry_opts(provider, request, deltas, notify, MAX_ATTEMPTS, None).await
}

/// [`stream_with_retry`] with a configurable attempt cap (`1` disables retries) and an optional
/// `wake` notifier so the user can skip the backoff wait and retry immediately.
pub async fn stream_with_retry_opts(
    provider: &dyn Provider,
    request: &Request,
    deltas: DeltaSink<'_>,
    notify: &(dyn Fn(RetryNotice) + Send + Sync),
    max_attempts: u32,
    wake: Option<&tokio::sync::Notify>,
) -> Result<Response, LlmError> {
    let attempt = move || async move {
        let arrivals = |delta| deltas(delta);
        let watched = Watched::new(&arrivals);
        let outcome = provider.stream(request, &|delta| watched.delta(delta)).await;
        (outcome, watched.delivered())
    };
    retrying(attempt, notify, max_attempts, wake).await
}

/// [`stream_with_retry_opts`] for [`Provider::answer`].
pub async fn answer_with_retry(
    provider: &dyn Provider,
    request: &Request,
    extras: &Extras,
    arrivals: &dyn Arrivals,
    notify: &(dyn Fn(RetryNotice) + Send + Sync),
    max_attempts: u32,
    wake: Option<&tokio::sync::Notify>,
) -> Result<Answer, LlmError> {
    let attempt = move || async move {
        let watched = Watched::new(arrivals);
        let outcome = provider.answer(request, extras, &watched).await;
        (outcome, watched.delivered())
    };
    retrying(attempt, notify, max_attempts, wake).await
}

/// Passes a reply on, and remembers whether any of it came.
struct Watched<'a> {
    arrivals: &'a dyn Arrivals,
    delivered: AtomicBool,
}

impl<'a> Watched<'a> {
    fn new(arrivals: &'a dyn Arrivals) -> Self {
        Self { arrivals, delivered: AtomicBool::new(false) }
    }

    fn delivered(&self) -> bool {
        self.delivered.load(Ordering::Relaxed)
    }
}

impl Arrivals for Watched<'_> {
    fn delta(&self, delta: Delta) {
        self.delivered.store(true, Ordering::Relaxed);
        self.arrivals.delta(delta);
    }

    fn details(&self, details: &Details) {
        self.arrivals.details(details);
    }
}

/// Sends a request until it is answered. `attempt` sends it once, and says how that went and
/// whether any of the reply got through.
async fn retrying<T, Sent>(
    attempt: impl Fn() -> Sent,
    notify: &(dyn Fn(RetryNotice) + Send + Sync),
    max_attempts: u32,
    wake: Option<&tokio::sync::Notify>,
) -> Result<T, LlmError>
where
    Sent: Future<Output = (Result<T, LlmError>, bool)>,
{
    let max_attempts = max_attempts.max(1);
    let mut tries = 1;
    loop {
        let (outcome, delivered) = attempt().await;
        let error = match outcome {
            Ok(answer) => return Ok(answer),
            Err(error) => error,
        };
        if !error.retryable() || delivered || tries >= max_attempts {
            return Err(error);
        }
        let wait = next_wait(tries, error.retry_after);
        tries += 1;
        let notice = RetryNotice { attempt: tries, max_attempts, wait, reason: error.message };
        if let Some(wake) = wake {
            let woken = wake.notified();
            tokio::pin!(woken);
            woken.as_mut().enable();
            notify(notice);
            tokio::select! {
                biased;
                () = woken => {}
                () = tokio::time::sleep(wait) => {}
            }
        } else {
            notify(notice);
            tokio::time::sleep(wait).await;
        }
    }
}

fn base_backoff(attempt: u32) -> Duration {
    let index = attempt.saturating_sub(1) as usize;
    let secs = BACKOFF_SECS.get(index).copied().unwrap_or(LONGEST_WAIT.as_secs());
    Duration::from_secs(secs).min(LONGEST_WAIT)
}

/// Centered jitter in `[0.75 * base, 1.25 * base]`, capped at [`LONGEST_WAIT`]. `unit` is in `[0.0, 1.0)`.
fn backoff_with_jitter(attempt: u32, unit: f64) -> Duration {
    let base_ms = base_backoff(attempt).as_millis() as f64;
    let factor = 0.75 + 0.5 * unit.clamp(0.0, 1.0);
    Duration::from_millis((base_ms * factor).round() as u64).min(LONGEST_WAIT)
}

/// Honors a server's `Retry-After` / `retry-after-ms` hint, adding a small positive spread when
/// non-zero so parallel sub-agents with identical hints do not collide.
fn retry_after_with_jitter(hint: Duration, unit: f64) -> Duration {
    if hint.is_zero() {
        return Duration::ZERO;
    }
    let extra = Duration::from_millis((RETRY_AFTER_JITTER_MS as f64 * unit.clamp(0.0, 1.0)) as u64);
    hint.saturating_add(extra).min(LONGEST_WAIT)
}

/// Uniform-ish value in `[0.0, 1.0)` from std's per-call random hash seed plus a monotonic counter.
fn jitter_unit() -> f64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(n);
    hasher.write_u64(nanos);
    // Use the upper 53 bits for an exact f64 mantissa in [0.0, 1.0).
    let bits = hasher.finish() >> 11;
    (bits as f64) / ((1u64 << 53) as f64)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::{
        Cache, ErrorKind, Keep,
        testing::{ScriptedProvider, Step, say},
    };

    #[test]
    fn base_waits_ramp_up_progressively_and_jitter_stays_within_bounds() {
        assert_eq!(base_backoff(1), Duration::from_secs(1));
        assert_eq!(base_backoff(2), Duration::from_secs(3));
        assert_eq!(base_backoff(3), Duration::from_secs(8));
        assert_eq!(base_backoff(4), Duration::from_secs(16));
        assert_eq!(base_backoff(5), Duration::from_secs(30));
        assert_eq!(base_backoff(6), LONGEST_WAIT);

        assert_eq!(backoff_with_jitter(1, 0.0), Duration::from_millis(750));
        assert_eq!(backoff_with_jitter(1, 0.5), Duration::from_millis(1000));
        assert_eq!(backoff_with_jitter(1, 1.0), Duration::from_millis(1250));
        assert_eq!(backoff_with_jitter(2, 0.0), Duration::from_millis(2250));
        assert_eq!(backoff_with_jitter(2, 0.5), Duration::from_millis(3000));
        assert_eq!(backoff_with_jitter(2, 1.0), Duration::from_millis(3750));
        assert_eq!(backoff_with_jitter(5, 0.0), Duration::from_millis(22_500));
        assert_eq!(backoff_with_jitter(5, 1.0), Duration::from_millis(37_500));
        assert_eq!(backoff_with_jitter(6, 1.0), LONGEST_WAIT);
    }

    #[test]
    fn retry_after_respects_zero_cap_and_adds_small_spread() {
        assert_eq!(retry_after_with_jitter(Duration::ZERO, 0.9), Duration::ZERO);
        let spread = retry_after_with_jitter(Duration::from_secs(2), 0.5);
        assert!(spread >= Duration::from_secs(2) && spread <= Duration::from_millis(2250));
        assert_eq!(retry_after_with_jitter(Duration::from_secs(120), 0.9), LONGEST_WAIT);
    }

    /// Both ways of asking go through the same loop: what follows holds for either.
    #[tokio::test]
    async fn a_reply_is_asked_for_again_until_some_of_it_has_come() {
        let busy = || LlmError { retry_after: Some(Duration::ZERO), ..LlmError::new(ErrorKind::Unavailable, "Overloaded") };
        let request = Request::new("some-model");
        let extras = Extras::default().cache(Cache::Automatic(Keep::Hour));

        let provider = ScriptedProvider::new([Step::Fail(busy()), Step::Fail(busy()), say("Hello.")]);
        let notices = Mutex::new(Vec::new());
        let notify = |notice: RetryNotice| notices.lock().unwrap().push((notice.attempt, notice.reason));
        let answer = answer_with_retry(&provider, &request, &extras, &|_| {}, &notify, MAX_ATTEMPTS, None).await.unwrap();
        assert_eq!(answer.response.message.text(), "Hello.");
        assert_eq!(*notices.lock().unwrap(), [(2, "Overloaded".to_string()), (3, "Overloaded".to_string())]);
        assert_eq!(provider.extras(), vec![Some(extras.clone()); 3], "asked for the same way each time");

        // Once some of it is on screen, asking again would write it twice.
        let provider = ScriptedProvider::new([Step::FailAfter { text: "Hel".into(), error: busy() }, say("Hello.")]);
        let error = answer_with_retry(&provider, &request, &extras, &|_| {}, &|_| {}, MAX_ATTEMPTS, None).await.unwrap_err();
        assert_eq!((error, provider.requests().len()), (busy(), 1));

        let provider = ScriptedProvider::new([Step::Fail(LlmError::new(ErrorKind::Invalid, "No such model")), say("Hello.")]);
        assert!(answer_with_retry(&provider, &request, &extras, &|_| {}, &|_| {}, MAX_ATTEMPTS, None).await.is_err());
        assert_eq!(provider.requests().len(), 1);

        let provider = ScriptedProvider::new([Step::Fail(busy()), say("Hello.")]);
        assert_eq!(stream_with_retry(&provider, &request, &|_| {}, &|_| {}).await.unwrap().message.text(), "Hello.");
        assert_eq!(provider.extras(), [None, None]);
    }

    #[test]
    fn jitter_spreads_parallel_retries() {
        let samples: std::collections::HashSet<u64> = (0..16).map(|_| (jitter_unit() * 1_000_000.0) as u64).collect();
        assert!(samples.len() > 8, "expected varied jitter samples, got {samples:?}");
    }
}
