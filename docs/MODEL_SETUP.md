# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its QNN runtime libraries. Do not install QNN separately or set QNN paths.

## Targets

Pick the folder for your device's SoC:

| SoC | Target folder |
| --- | --- |
| QCS8550 | `qcs8550_qnn248` |
| QCS9075 | `qcs9075_qnn248` |
| QCS8625 | `qcs8625_qnn248` |
| QCS8275 | `qcs8275_qnn248` |

## Download

From the Demo root, in the activated environment, download the shared resources once and then one target:

```bash
hf download APLUX-Pandora/DepthPro2-S --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/DepthPro2-S --local-dir models --include "targets/<target-folder>/*"
```

Run `hf auth login` first if the repository is private. Keep one target per model folder: to switch devices, move the old `targets/` folder out or download into a new folder.

## Folder layout

After the download, `models/` looks like this:

```text
models/
  models.json
  SHA256SUMS
  targets/
    <target-folder>/
      depthpro2-s.bin.aidem
```

The SDK reads `models.json`, checks that the shared resources and one complete target are present, and reports what is missing. `hf download` verifies each large file's checksum.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| Missing model target | Install the device target listed above |
| Incorrect graph size | Reinstall the matching device package |
| Model authorization error | Check device activation |
