# VisoMaster Overhaul — Simplified Theme System

VisoMaster replaces legacy monolithic QSS files with a **13-token Theme Manager** (`app/ui/theme/`) backed by human-readable JSON theme files in the app-root `themes/` folder (`app/storage/theme_store.py`), while keeping the active theme ID preference in `app_data.db`.

## Theme Tokens (`ThemeTokens`)

| Category | Token Keys | Purpose |
| :--- | :--- | :--- |
| **Backgrounds (4)** | `bg_base`, `bg_surface`, `bg_header`, `bg_elevated` | Main window chrome, dock/card surfaces, widget/panel headers & tabs, interactive inputs/buttons |
| **Text (3)** | `text_primary`, `text_secondary`, `text_muted` | Primary copy, panel titles, placeholders/disabled text |
| **Accent & Chrome (3)** | `accent`, `danger`, `border` | Active selection/sliders/pins, warnings/errors, crisp 1px dividers & top toolbar separation |
| **Typography (3)** | `font_family`, `font_size_base`, `font_mono` | UI font (curated dropdown), base point size, monospaced timecode font (curated dropdown) |

## Shareable `themes/` Folder & Built-in Presets
- All themes live as formatted UTF-8 `.json` files inside `<app_root>/themes/`.
- Built-in presets (`dark.json`, `midnight.json`, `light.json`) are seeded automatically if missing and protected from deletion in the UI.
- Open **View → Theme Manager...** to preview presets, pick any color token (including **Widget / Panel Headers**), choose UI and monospace fonts from curated installed-font dropdowns, save custom themes to `themes/<slug>.json`, open the `themes/` folder directly, or click **Reload** after dropping in a shared `.json` theme from another user.
- Existing custom themes created in older `app_data.db` builds are automatically migrated into `themes/` on startup.
