# Open todos

Remove an item in the commit that does it. Test slides stay private, here too: see
[AGENTS.md](AGENTS.md).

Order: exposure by the subject (color, item 1), then the measured run over 100 slides, then the rest.
Upscaling comes last. The settings were tuned on slides of few boxes from one scanner, so check
every tuned value on other boxes and scanners before trusting it.

## Color and exposure (in order)

1. **Expose for the subject, not the whole picture.** A detected face limits the brightening of
   bright tones (`max_face_brightness`), but a face that stays dark, such as a backlit subject, does
   not raise it. Limiting the boost by the brightest areas does not work: a lamp or a sunlit
   background then keeps the whole picture too dark.
2. **Rest of the color cast.**
   - A large warm area, such as a wall, fills the brightness bands and leaves gray and white clothes
     bluish.
   - `max_cast_shift` stops some corrections early, but a higher value overshoots on others.
   - The curve extends the first band's cast to all blacks, which tints dark backgrounds. Fading it out
     below the first band is untested.

   Tried and not kept: choosing the neutral pixels again in the brightest band too (a pale evening sky
   turned cream), more than two passes (drift to the main color of the picture), starting a band from
   the cast of the brighter one (overshoots), finer bands, a band for near-black.
3. **Judge grain by what is normal at that darkness.** `shadow_grain_limit` is one fixed value, but
   grain depends on film and scan resolution. Limit the grain, not the color noise: in lifted shadows
   the grain grows more.
4. **Real color of the light against a cast** (candlelight, brick, low sun). Nothing detects the light
   of a scene, so low sun can become neutral with blue shadows, and a sky that fills the bright bands
   gets paler. Collect real examples first.
5. **Blend weakly filled bands of the gray balance with their neighbours** instead of only weakening
   them.
6. **Soften the hard limits for dark scenes** in the scene key.
7. **Correct fading by the loss of dye.** Compare the method of
   [Faded Balancer](https://github.com/fabiocolor/Faded-Balancer-OFX) (MIT, works in optical density)
   with the current gray balance. Risk: real warm light turns neutral.

## Dust

Dust removal changes only masked pixels. Not wanted: generative repair of the whole picture,
colorization of the result, invisible watermarks; they invent content or alter pixels.

1. **Manual mask correction:** an optional mask per slide that adds or removes spots. It is the safe
   way to remove thick threads and hairs that touch an object: they are rare, and no rule tried so far
   tells them from picture detail.
   - Allowing long, isolated marks to be wider and softer finds such threads, but mostly
     marks seams, folds and similar detail, even if it requires a neutral color and a calm background.
2. **Missed dust.** Many small specks and fibres stay, most of them because of `texture_ratio`, others
   because they are no candidate at all. A lower `texture_ratio` finds more, but also far more false
   spots on overexposed slides. Label those spots first, then decide.
   - Finished detector not tried yet: [gradusnikov/film-dust](https://github.com/gradusnikov/film-dust)
     (MIT, made for negatives). Adopt a detector only if it masks no known picture detail.
   - Rejected: [magholmes/film-dust](https://github.com/magholmes/film-dust) (its additional finds are
     mostly tiny specks, on grainy slides hard to tell from grain, and it marks the slide frame),
     [NegPy PR 1798](https://github.com/marcinz606/NegPy/pull/1798) (finds little of the missed dust and
     marks thin objects and folds), Bringing Old Photos Back to Life (hardly finds film dust),
     Spotless-Film (all rights reserved).
3. **Learned filter, only if item 2 is not enough.** A small network of our own that looks at
   each candidate and can only reject it.
   - Infrared cleaning in the scanner leaves striped patches and dark crescents beside removed specks.
     Public dust data does not contain them.
   - Training data: cut out confirmed defects, multiply them onto clean areas, add look-alikes (twigs,
     seams, lettering, bright grain), and split training and test by slide. The datasets of
     [FilmDamageSimulator](https://github.com/daniela997/FilmDamageSimulator) add shapes and an outside
     test; check their license first.
   - Adopt it only if it masks no known picture detail on slides not used for training.
4. **Provenance:** write the changes and the models used into the XMP of the results (IPTC
   `DigitalSourceType`).
5. **Compare with Topaz Dust & Scratch** on a few slides, on the own PC. Needs a license.

## Grain and repairs

- **Telea:** scale `telea_max_area_px` with the picture or drop it from `auto`; on large scans it fills
  almost nothing.

Not needed: matching the grain in repairs. LaMa's fills have slightly less grain than their surroundings,
but in a blind comparison at 200 % repaired and untouched spots could not be told apart. Fills longer
than 130 px were not part of it.

## Faces

Recommended: drop the face step. CodeFormer works at 512 px, so it shrinks larger faces and loses real
detail. [GFPGAN](https://github.com/TencentARC/GFPGAN) and
[RestoreFormer++](https://github.com/wzhouxiff/RestoreFormerPlusPlus) work at that size too. Keep a face
model only if small faces are common in a set and restored ones are wanted. Test: shrink sharp faces,
restore them, and require that people who know the person still recognize them in a blind comparison.
YuNet stays in any case: it protects faces from the dust step.

## Working with large sets

- **Measured run over 100 slides:** peak memory, disk space and time per slide. The cache takes hundreds
  of MB for each large scan, and nothing checks the free space.
- **Review:** no order by risk (warnings, large exposure change, deep trims, strong cast) and no command
  that adds an override for a picture.
- **Progress:** no remaining time, no log file per run, and the manifests are only written at the end.
- **Archive format:** a 16-bit TIFF of an 8-bit JPEG takes much space. Decide between JPEG only, TIFF
  for selected pictures, and JPEG XL.
- **Black-and-white and toned pictures:** the gray balance removes an intended sepia tone. There is no
  detection, no gray output and no setting that keeps the tone.
- **Duplicates and orientation:** nothing finds a slide that was scanned twice, sideways or mirrored.
- **Metadata:** results of pictures without a color profile have none either; embed sRGB. Warn if a
  profile is not sRGB.

## Measuring

- **Before/after page** with fixed crops and blind votes, beside the numbers of `mise run eval-real`.
- **Speed and memory check.**
- **Slides kept out of tuning,** from other boxes.
- **Same result with 1 and N threads:** a test for it.

Not useful: quality scores that need no reference (NIQE, BRISQUE, CLIP-IQA+, MUSIQ, TOPIQ, FGResQ). In
a trial NIQE and BRISQUE mostly rated a picture better after a false repair had erased detail, and the
others mostly did not reward correct dust removal. Ranking crops by pixel difference picks dark
backgrounds after a color change.

## Technology

- **`ort`:** upgrade from rc.13 to [rc.15](https://github.com/pykeio/ort/releases/tag/v2.0.0-rc.15),
  together with ONNX Runtime (see AGENTS.md); rc.14 needs an explicit `Environment`.
- **AMD graphics cards:** not supported. MIGraphX is the candidate, untested.
- **Dependencies:** a cargo-deny task.

## Checked and not planned

Judged from papers and project pages, not tested:

- **[NAFNet](https://github.com/megvii-research/NAFNet)** (deblurring): its motion blur data is made from
  video frames, not film.
- **[FBCNN](https://github.com/jiaxi-jiang/FBCNN)** (JPEG damage): only useful if a scan shows visible
  blocks.
- **[HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet)** (dark photos): trained on digital photos.
- **[MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN)** (repair): its weights have non-commercial
  terms, and LaMa already does this job.
- **[SAM 2](https://github.com/facebookresearch/sam2)** (masks): needs a click for every defect.

## Upscaling (lowest priority)

Only after everything above. It would be an optional extra copy for a crop, a large print or a small
source, never part of the master.

What we know:

- **High-resolution scans have pixels to spare.** Slide films resolve about 40 to 50 line pairs per mm
  at 30 % contrast, which 2,030 to 2,540 dpi can hold ([Vitale, Film Grain, Resolution and Fundamental
  Film
  Particles](https://cool.culturalheritage.org/videopreservation/library/film_grain_resolution_and_perception_v24.pdf),
  measured without a camera lens). A scan with 10,000 dpi has about four times as many pixels per
  side. Upscaling it whole adds pixels, not detail from the slide.
- **More detail means more invention.** The closer a result must stay to the original, the less
  natural it can look, whatever the model
  ([Blau and Michaeli, 2018](https://arxiv.org/abs/1711.06077)). In newer generative models the main
  fault is no longer missing detail but too much and wrong detail
  ([study of 2026](https://arxiv.org/abs/2603.05010)). Faces are the largest risk.
- **None of the tools below is tested yet.** Grain is a likely problem, because a model can
  take it for texture.

Tools to try, the most faithful first:

1. **Lanczos:** invents nothing. It is the baseline a model has to beat.
2. **Models trained for the smallest error:** [SwinIR](https://github.com/JingyunLiang/SwinIR)
   (Apache-2.0; the real-world weights with `PSNR` in the name, 2x and 4x) and RealESRNet_x4plus from
   [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause; its authors call the results
   over-smooth).
3. **GAN models, sharper but inventing texture:** RealESRGAN_x2plus from the same project, and
   [HAT](https://github.com/XPixelGroup/HAT) (Apache-2.0; `Real_HAT_GAN_SRx4` is the more faithful of
   its two real-world models).
4. **Diffusion models, only for a clearly marked creative copy:**
   [SeedVR2](https://github.com/IceClear/SeedVR2) (Apache-2.0, one step),
   [SUPIR](https://github.com/Fanghua-Yu/SUPIR) and [HYPIR](https://github.com/XPixelGroup/HYPIR)
   (own licenses with rules for commercial use: read them first).

[spandrel](https://github.com/chaiNNer-org/spandrel), which `mise-tasks/export_onnx.py` already uses for
SCUNet, also loads ESRGAN, SwinIR and HAT, so groups 2 and 3 could follow the same way to ONNX and
through the same tiles.

First test: shrink sharp crops of 10,000 dpi scans to a quarter, which keeps nearly all detail of the
slide, and take that as the truth. Shrink it again to a half and a quarter, enlarge it with groups 1
to 3, and compare with the truth by error and blind by eye, faces separately. Stop if no model beats
Lanczos without changing a face.
