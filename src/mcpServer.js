import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { textSchema } from "./schemas.js";
import { spawn } from "child_process";
import { fileURLToPath } from "url";
import { dirname, join } from "path";

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

function callPythonNer(text, threshold = 0.5) {
    return new Promise((resolve, reject) => {
        const pythonScript = join(__dirname, "ner_model.py");
        const process = spawn("python", [pythonScript, text]);
        let stdout = "";
        let stderr = "";
        process.stdout.on("data", (data) => { stdout += data.toString(); });
        process.stderr.on("data", (data) => { stderr += data.toString(); });
        process.on("close", (code) => {
            if (code !== 0) {
                reject(new Error(`Python process failed: ${stderr}`));
                return;
            }
            try {
                const result = JSON.parse(stdout);
                const filteredEntities = result.entities.filter(e => e.confidence >= threshold);
                resolve({ ...result, entities: filteredEntities });
            } catch (e) {
                reject(new Error(`Failed to parse Python output: ${e.message}`));
            }
        });
        process.on("error", (err) => {
            reject(new Error(`Failed to start Python process: ${err.message}`));
        });
    });
}

export function setupServer() {
    const server = new McpServer({
        name: "xlm-roberta-ner",
        version: "1.0.0"
    });

    server.tool(
        "extract_named_entities",
        "Extract named entities (PER, ORG, LOC, MISC) from multilingual text using XLM-Roberta NER model",
        textSchema.shape,
        async (args) => {
            try {
                const { text, language = "en", model = "base", threshold = 0.5 } = args;
                let result;
                try {
                    result = await callPythonNer(text, threshold);
                } catch (pythonError) {
                    result = fallbackNer(text, threshold);
                    result.fallback = true;
                    result.fallback_reason = pythonError.message;
                }
                return {
                    content: [
                        {
                            type: "text",
                            text: JSON.stringify(
                                {
                                    text: result.text,
                                    entities: result.entities,
                                    model_used: result.model || `xlm-roberta-${model}`,
                                    language: result.language || language,
                                    total_entities: result.entities.length,
                                    fallback: result.fallback || false
                                },
                                null,
                                2
                            )
                        }
                    ]
                };
            } catch (error) {
                if (error.name === "ZodError") {
                    throw new Error(`Validation Error: ${error.message}`, { cause: error });
                }
                throw error;
            }
        }
    );

    return server;
}

function fallbackNer(text, threshold) {
    const entities = [];
    const words = text.split(/\s+/);
    const knownLocations = ["London", "Paris", "Berlin", "Tokyo", "New York", "Rome", "Madrid", "Sydney"];
    const knownOrgs = ["Google", "Microsoft", "Apple", "Amazon", "Meta", "OpenAI"];
    const knownPersons = ["John", "Mary", "Satoshi", "Einstein", "Newton"];
    words.forEach((word, index) => {
        const clean = word.replace(/[^a-zA-Z]/g, "");
        if (clean.length < 2) return;
        if (knownLocations.includes(clean)) {
            entities.push({ text: clean, type: "LOC", start: text.indexOf(word), end: text.indexOf(word) + word.length, confidence: 0.9 });
        } else if (knownOrgs.includes(clean)) {
            entities.push({ text: clean, type: "ORG", start: text.indexOf(word), end: text.indexOf(word) + word.length, confidence: 0.85 });
        } else if (knownPersons.includes(clean)) {
            entities.push({ text: clean, type: "PER", start: text.indexOf(word), end: text.indexOf(word) + word.length, confidence: 0.8 });
        } else if (clean[0] === clean[0].toUpperCase() && clean.length > 3 && !["The", "This", "That", "What", "When", "Where", "How"].includes(clean)) {
            entities.push({ text: clean, type: "MISC", start: text.indexOf(word), end: text.indexOf(word) + word.length, confidence: 0.6 });
        }
    });
    return { text, entities: entities.filter(e => e.confidence >= threshold), model: "fallback-heuristic" };
}
