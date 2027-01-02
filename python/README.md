# lmdistill (Python)

The training half of [lmdistill](https://github.com/goodput-dev/lmdistill): it turns traffic captured by the lmdistill proxy into a canonical dataset and trains a smaller student on a hosted service: Tinker, the Fireworks Training API, OpenAI, Together AI, Amazon Bedrock, Google Vertex AI, Azure OpenAI or Nebius.

```bash
pip install './python[tinker]'           # from a checkout of this repository; or [fireworks], [bedrock], [vertex], [all]
lmdistill-train backends                 # capability matrix
lmdistill-train --backend tinker --config experiment.yaml --dry-run
```

Live runs use your own provider credentials and are billed by the provider. See the [usage guide](https://github.com/goodput-dev/lmdistill/blob/main/docs/hosted-training.md) and the [design doc](https://github.com/goodput-dev/lmdistill/blob/main/docs/design/hosted-training.md).
