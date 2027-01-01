# Tuning

`config.toml` explains every setting next to its default. This page tells which one to change.

Copy `review/` first: the next run replaces the sheets. Then change one thing, run the same sample
again and compare. Color settings are quick to try: dust removal and denoising come from the cache.

`phr watch` reads the config only when it starts, so restart it after a change.

## Settings for some pictures only

Slides of one box often share a problem. An override changes settings only for the paths it matches:

```toml
[[overrides]]
match = "Box 07/*"            # relative to input_dir, or to 01_inbox
steps = { color = { max_cast_shift = 0.7, saturation = 1.2 } }
```

In the inbox a picture can get another name (`0001_2.jpg`). An override for a single picture must use
the name it has in `05_originals`.

If several overrides match, they apply in order. `phr run` warns about one that matches nothing.

## TIFF or JPEG (`[steps.export]`)

A 16-bit TIFF takes about 20 times the space of the JPEG. It is lossless and leaves room for strong
edits, but holds no more detail of the slide than an 8-bit original. For a large set of JPEG scans, set
`tiff16 = false` and switch the TIFF on for the pictures that matter most, and for TIFF originals:

```toml
[[overrides]]
match = "Box 07/0012.jpg"
steps = { export = { tiff16 = true } }

[[overrides]]
match = "*.tif*"               # .tif and .tiff
steps = { export = { tiff16 = true } }
```

Choose them before `phr clean --yes`: until then, dust removal and denoising come from the cache.
Switching a format off does not delete files that are already there.

## Dust and scratches (`[steps.dust]`)

The review sheet shows in red what is replaced.

| Problem | Change |
|---|---|
| details are red: lettering, stars, reflections in eyes | raise `texture_ratio`; lower `edge_ratio` or `max_neighbour_frac` |
| soft details are red: blurred twigs, blossoms, ground | lower `max_edge_width_ratio` (1.7), or set `max_edge_width_px` (4.4) for a sharp scanner |
| seams, creases or printed lines are red | set `max_line_width_px` (5.5); raise it if thick hairs stay |
| grain of an overexposed slide is red | raise `min_contrast_white` (0.14) |
| clear dust stays on smooth areas | lower `k_sigma_dark` or `texture_ratio` |
| large specks stay | raise `max_spot_px` |
| bright scratches stay | `polarity = "both"`; check that lamps and reflections stay |

## Grain (`[steps.denoise]`)

| Problem | Change |
|---|---|
| too smooth, looks like plastic | lower `strength_luma` (0.2) |
| still grainy | raise `strength_luma` (0.5) or lower `noise_full` |
| colored blotches in dark areas | raise `strength_chroma` |
| a fine-grained slide loses its grain | raise `noise_floor` and `noise_full`; the manifest has the measured grain in `noise_before` |

`method = "scunet"` uses another model that takes twice as long and shifts colors a little more. Get
it first:

```text
target/release/phr models download scunet
mise run models-export -- --only scunet
```

## Color and brightness (`[steps.color]`)

| Problem | Change |
|---|---|
| a color cast stays | raise `max_cast_shift` (0.7); with the warning "levels gain limited" raise `max_gain` |
| sunset, candlelight or lamp light became neutral | lower `neutralize_strength` (0.3) for these pictures; if that is not enough, also `levels_mode = "linked"` |
| colorful scenes lose color | the same, with `neutralize_strength` 0.5 |
| colors too strong | lower `saturation` |
| dusk or a dark room became too bright | `auto_exposure = false` for these pictures; or set `max_exposure_ev` below the `ev` in the manifest (if that is 0, lower `exposure_strength`) |
| faces are too bright | lower `max_face_brightness` (0.72); a face that is bright in the scan stays so |
| bright parts beside a face look dull or flat, `face_limit` is in the manifest | raise `max_face_brightness` (0.82; 1 turns the limit off) |
| faces are too dark | raise `min_face_brightness` (0.45); if `face_lift` in the manifest shows an `ev` at the limit, raise `max_face_lift_ev` (1.5) |
| a dark mood is lost, or haze and grain show, `face_lift` is in the manifest | lower `max_face_lift_ev` for these pictures (0.5; 0 turns it off) |
| a dark slide stays too dark | raise `exposure_p90_target` (0.8); with the warning "exposure boost limited" raise `max_exposure_ev`; if `ev` in the manifest is 0, raise `exposure_min` (0.35) |
| shadows too dark | raise `shadow_lift` (0.7) or lower `shadow_lift_below_ev` (1.0) |
| shadows look flat or hazy | lower `shadow_lift` (0.3; 0 turns it off) |
| grain or streaks in brightened shadows | lower `shadow_grain_limit` (0.25) |
| detailed shadows stay dark, `grain_held_share` in the manifest is high | raise `shadow_grain_limit` (0.4) |
| warning "clipping" | raise `white_percentile` (99.98) or lower `black_percentile` (0.01) |
| the picture looks flat | `contrast_clahe = 1.5` |

## Scan border (`[steps.border]`)

| Problem | Change |
|---|---|
| streaks along an edge, with the warning that the limit is reached or a corner is not trimmed | raise `max_trim` (0.03) for this picture |
| picture is cut off at an edge | `enabled = false` for this picture |

## Faces (`[steps.faces]`)

Off by default. CodeFormer can change how a person looks, and its license forbids commercial use. To
try it, get the model first (for another config than `config.toml`, set `PHR_CONFIG` for both commands):

```text
target/release/phr models download codeformer
mise run models-export -- --only codeformer
```

Then set `enabled = true` in an override for the pictures that need it, and compare every face with
the original.

## Without a graphics card

The models then run on the processor: minutes per picture. `method = "nlmeans"` in `[steps.denoise]`
and `method = "telea"` in `[steps.inpaint]` do without them and take seconds, but the results are
weaker.
