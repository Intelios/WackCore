# Where the logos came from

They arrived through Godot-Bench and WackCode, and were compared with their sources in December 2026.

| Files | Source |
| --- | --- |
| Everything not named below | [Lobe Icons](https://github.com/lobehub/lobe-icons) 1.107.0 or earlier, [MIT](../LICENSE.lobe-icons) |
| `meta.svg`, `xiaomi.svg` | [Simple Icons](https://simpleicons.org), CC0 |
| `cognition.svg`, `nova.svg` | Redrawn before they reached Godot-Bench. Their source wasn't recorded. Both match the shapes of Lobe Icons' Devin and Nova |
| `gemma.svg` | Simplified by hand: the star at the centre of Google's mark, whose construction lines disappear at the size of a line of text |
| `ergo.svg` | Redrawn from Amazon's Ergo launch artwork: an orange square with four curved cutouts. No vector source was published |
| `subquadratic.svg` | Subquadratic's symbol from [subq.ai/site/brand](https://subq.ai/site/brand), cropped to the mark |

`doubao.svg` is ByteDance's mark, because it stands for the Seed models too. `kimi`, `yi` and `longcat` come in two versions that differ only in their neutral: `#1F2328` on light, `#F0F2F5` on dark.

A new logo needs a square view box, a colour on every shape (or `currentColor` on all of them, for an ink logo) and a line here if it isn't from Lobe Icons. `cargo run -p wackcore-logos --example sheet` draws the whole set for a look.
