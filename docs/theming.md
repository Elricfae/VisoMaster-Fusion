# VisoMaster Overhaul — Simplified Theme System

VisoMaster replaces legacy monolithic QSS files with a **12-token Theme Manager** (`app/ui/theme/`) backed by the global `app_data.db` SQLite database.

## Theme Tokens (`ThemeTokens`)

| Category | Token Keys | Purpose |
| :--- | :--- | :--- |
| **Backgrounds (3)** | `bg_base`, `bg_surface`, `bg_elevated` | Main window chrome, dock/card surfaces, interactive inputs/buttons |
| **Text (3)** | `text_primary`, `text_secondary`, `text_muted` | Primary copy, panel titles, placeholders/disabled text |
| **Accent & Chrome (3)** | `accent`, `danger`, `border` | Active selection/sliders, warnings/errors, crisp 1px dividers |
| **Typography (3)** | `font_family`, `font_size_base`, `font_mono` | App font, base point size, monospaced timecode font |

## Built-in & Custom Themes
- Built-in presets (`VisoMaster Dark`, `Midnight Slate`, `Studio Light`) are seeded into `app_data.db` automatically and cannot be deleted.
- Open **View → Theme Manager...** to preview presets, customize any color or font token live, and save custom themes to `app_data.db`.
