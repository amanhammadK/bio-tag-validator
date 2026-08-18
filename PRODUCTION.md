# xlm-roberta-ner

Named entity recognition using XLM-RoBERTa with multi-language support

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your credentials
python ner.py
```


## Tools

- **extract_entities** — Extract named entities from text
- **batch_extract** — Extract entities from multiple texts

## Docker

```bash
docker build -t xlm-roberta-ner .
docker run -p 8080:8080 --env-file .env xlm-roberta-ner
```

## Health Check

```bash
curl http://localhost:8080/health
```

## API

Connect via MCP protocol:
- **SSE endpoint:** `http://localhost:8080/sse`
- **Message endpoint:** `http://localhost:8080/message`

## License

MIT
