# Data Notes

The public [conversation fixture](examples/palmistry_llava.sample.json) is fictional. Its filename illustrates the link to a teacher manifest. No matching photo is provided. Use this example to test the parser and required fields, never as a visual training label.

Run `python -m unittest discover -s tests -v` from the repository root. This also checks how the splitter groups augmented filenames. The private photographs and teacher annotations used for the research runs are excluded.

Local-only files:

- `data/images/`
- `data/palmistry_llava.json`
- `data/palmistry_llava.bak.json`
- `data/test_palmdata.json`
- `data/test_palmdata_backup.json`

## Expected Training Format

The palmistry SFT dataset follows the LLaVA single-image format:

```json
[
  {
    "id": "sample_hand_001",
    "image": "sample_hand_001.png",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\n请根据这张手掌图像生成结构化手相分析。"
      },
      {
        "from": "gpt",
        "value": "{\"palmistry_analysis\": { ... }}"
      }
    ]
  }
]
```

See the tracked example:

- [data/examples/palmistry_llava.sample.json](examples/palmistry_llava.sample.json)

## Privacy Recommendation

If the hand images come from real people, do not upload them to a public repository unless you have explicit permission and a clear privacy policy.
