# Data inventory

## Mirrors inspected (via `huggingface_hub`, no image download)

| Mirror | Verdict |
|---|---|
| `TheKernel01/Tiny-GenImage` (parquet, image+label+generator) | Rejected. Has train (28000) / validation (7000) splits and original-looking images, but only 7 generators: **no SD v1.4** (generator ids Real, ADM, BigGAN, GLIDE, Midjourney, SD15, VQDM, Wukong). Train is only 2000 fake per generator and 14000 shared real, so it cannot give sd14 >= 5500/class anyway. |
| `bitmind/GenImage_{ADM,BigGAN,MidJourney,glide,wukong,VQDM}` (parquet) | Rejected. Single `train` split, `image` column only (no label, no real/fake, no val), very large shards (ADM 162000 images / 19 GB). No SD14/SD15 repos. |
| `shimei123/Genimage` (one zip per generator) | Not used. Val-only: `<gen>/0_real` + `<gen>/1_fake`, 6000 each, original files. No train split. |
| `nebula/GenImage-arrow` (HF save_to_disk Arrow streams) | **Chosen.** All 8 generators, both `train` and `test` splits, `image` stored as raw original bytes, plus `image_path` (e.g. `ADM/test/nature/ILSVRC2012_val_00000005.JPEG`), `label` (0 real, 1 fake), `md5`, `width`, `height`. |

## nebula/GenImage-arrow structure

`data/{train,test}/<gen_dir>/data-NNNNN-of-MMMMM.arrow` (Arrow IPC stream, ~500 MB shards).
gen_dir: `stable_diffusion_v_1_4`, `stable_diffusion_v_1_5`, `Midjourney`, `ADM`, `glide`, `wukong`, `VQDM`, `BigGAN`.
Splits: `train` (large; sd14 = 161997 fake + 162000 real in 189 shards) and `test` (GenImage's official val set, ~6000 per class per generator, 3-8 shards).
Train shards are label-shuffled. Test shards are sorted by label (all nature first, ai last).

## Generator map (mirror -> repo key)

| key | mirror dir | val/test split in mirror | train downloaded |
|---|---|---|---|
| sd14 | stable_diffusion_v_1_4 | yes | yes (training generator) |
| sd15 | stable_diffusion_v_1_5 | yes | no (not needed) |
| midjourney | Midjourney | yes | no |
| adm | ADM | yes | no |
| glide | glide | yes | no |
| wukong | wukong | yes | no |
| vqdm | VQDM | yes | no |
| biggan | BigGAN | yes | no |

All 8 generators have a real test split, so none is "test carved from train".
Only sd14 train was downloaded because the project trains on sd14 only; train for the others is available in the mirror if ever needed.

## Layout and format

`data/raw/<generator>/{train,val}/{ai,nature}/<original filename>`. Mirror `test` -> local `val`. `nature` = real, `ai` = fake.
**Original bytes and format are preserved** (files are written verbatim from the Arrow `image` column): real images are `.JPEG` (ImageNet), fake images are mostly `.png` (ADM `.PNG`). So real-vs-fake file format differs; a later shortcut check must account for this.
Real images are ImageNet; the test `nature` sets of different generators are different samples of the same pool (no filename overlap between adm and sd14 in the downloaded subset).

## Downloaded counts (`scripts/download_subset.py --out data/raw --per-class 6000`)

sd14 train: 6000 * 1.2 margin = 7200/class. Val: 1000/class per generator.

| generator | train/ai | train/nature | val/ai | val/nature |
|---|---|---|---|---|
| sd14 | 7200 | 7200 | 1000 | 1000 |
| sd15 | - | - | 1000 | 1000 |
| midjourney | - | - | 1000 | 1000 |
| adm | - | - | 1000 | 1000 |
| glide | - | - | 1000 | 1000 |
| wukong | - | - | 1000 | 1000 |
| vqdm | - | - | 1000 | 1000 |
| biggan | - | - | 1000 | 1000 |
