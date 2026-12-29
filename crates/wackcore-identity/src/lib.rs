//! Which app is using WackCore.
//!
//! A few requests carry the app's name, and a few errors are sentences shown to the person using
//! it. Both belong to the app, so it says once who it is and hands the same [`AppIdentity`] to
//! whatever needs one.

/// An app's name, version and the words its messages use.
///
/// ```
/// use wackcore_identity::AppIdentity;
///
/// let app = AppIdentity::new("Tale Spinner", "1.4.0").connections_in("Settings › Connections");
/// assert_eq!(app.user_agent(), "Tale-Spinner/1.4.0");
/// assert_eq!(app.tool_namespace(), "tale_spinner");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppIdentity {
    name: String,
    version: String,
    tool_namespace: String,
    tool_description: String,
    connections: Option<String>,
    site: Option<String>,
}

impl AppIdentity {
    /// `name` as people know it, and the app's own `version`: usually
    /// `env!("CARGO_PKG_VERSION")` in the app's crate.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        let name = name.into();
        Self {
            tool_namespace: namespace(&name),
            tool_description: format!("Local {name} tools."),
            version: version.into(),
            connections: None,
            site: None,
            name,
        }
    }

    /// Where the app lets people manage their providers ("Settings › Providers"), so errors about
    /// a connection can send them there.
    pub fn connections_in(mut self, place: impl Into<String>) -> Self {
        self.connections = Some(place.into());
        self
    }

    /// The group an app's tools are sent under, for the one route that wants them grouped (a
    /// ChatGPT plan), and what the model is told the group is. Without this it comes from the
    /// app's name. Changing it later throws away that route's prompt cache once.
    pub fn tools_as(mut self, namespace: impl AsRef<str>, description: impl Into<String>) -> Self {
        self.tool_namespace = self::namespace(namespace.as_ref());
        self.tool_description = description.into();
        self
    }

    /// The app's address on the web. OpenRouter lists the apps that use it, by this and the
    /// app's name, and is told neither unless an app gives this.
    pub fn site(mut self, address: impl Into<String>) -> Self {
        self.site = Some(address.into());
        self
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    /// The address given with [`Self::site`].
    pub fn web_address(&self) -> Option<&str> {
        self.site.as_deref()
    }

    pub fn tool_namespace(&self) -> &str {
        &self.tool_namespace
    }

    pub fn tool_description(&self) -> &str {
        &self.tool_description
    }

    /// `sentence` with where to go, when the app said: "Sign in again" becomes "Sign in again in
    /// Settings › Providers." Without a place it just ends.
    pub fn at_connections(&self, sentence: &str) -> String {
        match &self.connections {
            Some(place) => format!("{sentence} in {place}."),
            None => format!("{sentence}."),
        }
    }

    /// The app's name as a `User-Agent` product. Characters a header can't carry become `-`.
    pub fn product(&self) -> String {
        product(&self.name)
    }

    /// The whole `User-Agent`: name and version.
    pub fn user_agent(&self) -> String {
        if self.version.trim().is_empty() { self.product() } else { format!("{}/{}", self.product(), product(&self.version)) }
    }
}

/// `text` with everything outside an HTTP token as `-`, never empty.
fn product(text: &str) -> String {
    let token = |ch: char| ch.is_ascii_alphanumeric() || "!#$%&'*+-.^_`|~".contains(ch);
    let text: String = text.trim().chars().map(|ch| if token(ch) { ch } else { '-' }).collect();
    if text.is_empty() { "app".into() } else { text }
}

/// `text` as a tool group's name: lowercase letters, digits, `_` and `-`, at most 64 of them.
fn namespace(text: &str) -> String {
    let safe = |ch: char| if ch.is_ascii_alphanumeric() || ch == '-' { ch.to_ascii_lowercase() } else { '_' };
    let text: String = text.trim().chars().map(safe).take(64).collect();
    if text.is_empty() { "app".into() } else { text }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_app_does_not_say_comes_from_its_name() {
        let app = AppIdentity::new("WackCode", "3.3.0");
        assert_eq!((app.product().as_str(), app.user_agent().as_str()), ("WackCode", "WackCode/3.3.0"));
        assert_eq!((app.tool_namespace(), app.tool_description()), ("wackcode", "Local WackCode tools."));
        assert_eq!(app.at_connections("Sign in again"), "Sign in again.");
        assert_eq!(app.connections_in("Settings › Providers").at_connections("Sign in again"), "Sign in again in Settings › Providers.");
    }

    #[test]
    fn any_name_is_safe_in_a_header_and_a_tool_group() {
        let app = AppIdentity::new("Café 猫\r\nX-Evil: 1", "2 beta");
        assert_eq!(app.user_agent(), "Caf-----X-Evil--1/2-beta");
        assert_eq!(app.tool_namespace(), "caf_____x-evil__1");
        let app = AppIdentity::new("", "");
        assert_eq!((app.user_agent().as_str(), app.tool_namespace()), ("app", "app"));
    }
}
