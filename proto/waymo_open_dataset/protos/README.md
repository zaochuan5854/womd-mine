# Vendored Waymo Open Dataset protobuf definitions

Source: https://github.com/waymo-research/waymo-open-dataset
Commit: `99a4cb3ff07e2fe06c2ce73da001f850f628e45a` (master at vendoring time)
Files:
- `scenario.proto` (from `src/waymo_open_dataset/protos/scenario.proto`)
- `map.proto` (from `src/waymo_open_dataset/protos/map.proto`)
- `vector.proto` (from `src/waymo_open_dataset/protos/vector.proto`)

Copyright 2021/2023 The Waymo Open Dataset Authors.
Licensed under the Apache License, Version 2.0. See
`third_party/waymo_open_dataset/LICENSE` for the full license text.

Modifications:
- `scenario.proto`: removed the imports and fields for camera tokens and
  compressed lidar (`frame_camera_tokens`, `compressed_frame_laser_data`),
  reserving field numbers 12 and 13. All remaining messages and fields are
  unchanged. Unknown fields in raw records are skipped by protobuf when
  decoding with this schema.
- Generated `_pb2.py` modules live under
  `src/womomine/protos/waymo_open_dataset/protos/` and are checked into git.
  The import paths in the generated files are rewritten to package-relative
  imports. Regenerate with `scripts/gen_protos.sh`.
