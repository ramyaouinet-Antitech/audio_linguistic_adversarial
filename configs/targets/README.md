# API targets for the MCP server

Each `*.json` file here is a detector API the MCP server may call, addressed by clients as `api:<file name>`. Clients can't pass URLs, so this folder is the full list of what the server will contact.

The file format is the same as [`../api_detector.example.json`](../api_detector.example.json), plus one required field:

```json
{
  "name": "acme",
  "url": "https://api.acme.example/v1/detect",
  "headers": {"Authorization": "Bearer ${ACME_API_KEY}"},
  "response": {"score_path": "result.fake_probability", "score_meaning": "fake"},
  "authorization": "Who approved testing this detector, e.g. contract / ticket reference",
  "description": "optional, shown to clients"
}
```

- **`authorization`:** targets without it are listed but refused.
- **Secrets:** put them in `.env` (`${VAR}` is expanded) and never in these files.
- **Other location:** set `LING_ADV_MCP_TARGETS_DIR` to use a different folder.
