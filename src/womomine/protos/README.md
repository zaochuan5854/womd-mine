# Generated protobuf modules (Waymo Open Dataset)

These `_pb2.py` files are generated from the protobuf definitions in
`proto/waymo_open_dataset/protos/`, which are derived from
https://github.com/waymo-research/waymo-open-dataset (commit
`99a4cb3ff07e2fe06c2ce73da001f850f628e45a`) under the Apache License 2.0.
See `proto/waymo_open_dataset/protos/README.md` and
`third_party/waymo_open_dataset/LICENSE`.

Regenerate with `scripts/gen_protos.sh` (requires dev dependency
`grpcio-tools`). Camera/lidar fields are omitted from `scenario.proto`; unknown
fields in records are skipped by protobuf.
