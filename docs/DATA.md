# Data

**PAD-UFES-20** (Pacheco et al., Data in Brief 2020). CC BY 4.0. Original: https://data.mendeley.com/datasets/zr7vgbcyr2/1

The Mendeley API returned HTTP 502 on 2026-11-30, so we downloaded from the Hugging Face mirror
`SalmaneExploring/pad-ufes-20` (CC BY 4.0, same 2,298 images and metadata):

- `raw/metadata.csv`: SHA-256 `14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527`, 2,298 rows
- `raw/hf/all_images/imgs_part_{1,2,3}/*.png`: 2,298 PNGs, all joined to `metadata.csv` by `img_id`
- `features/dinov2_vitb14.npz`: frozen DINOv2 ViT-B/14 embeddings, 6 views per image (scripts/01)

**Not used as model inputs:** `biopsed` (perfect label-process leak: all cancers are biopsied), `diagnostic`,
`patient_id`, `lesion_id`, `img_id`. Patient IDs are used only for grouping folds and the bootstrap.
