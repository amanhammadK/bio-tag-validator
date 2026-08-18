/**
 * Mocks Named Entity Recognition using XLM-Roberta
 * @param {Object} args Arguments
 * @returns {Object} Result
 */
export function extractEntities({ text, language = "auto" }) {
    // Mock XLM-Roberta NER behavior
    const entities = [];

    // Very simple mock matching logic for demonstration
    if (
        text.includes("Paris") ||
        text.includes("London") ||
        text.includes("Tokyo") ||
        text.includes("New York")
    ) {
        entities.push({
            text: text.match(/(Paris|London|Tokyo|New York)/)[0],
            type: "LOC",
            confidence: 0.98
        });
    }

    if (
        text.includes("Google") ||
        text.includes("Microsoft") ||
        text.includes("Apple") ||
        text.includes("Amazon")
    ) {
        entities.push({
            text: text.match(/(Google|Microsoft|Apple|Amazon)/)[0],
            type: "ORG",
            confidence: 0.95
        });
    }

    if (text.includes("John") || text.includes("Mary") || text.includes("Satoshi")) {
        entities.push({
            text: text.match(/(John|Mary|Satoshi)/)[0],
            type: "PER",
            confidence: 0.92
        });
    }

    // Some random general entity
    if (entities.length === 0) {
        const words = text.split(" ");
        if (words.length > 2) {
            entities.push({
                text: words[Math.floor(words.length / 2)],
                type: "MISC",
                confidence: 0.75
            });
        }
    }

    return {
        text,
        languageDetected: language === "auto" ? "en" : language,
        entities,
        model: "XLM-Roberta-NER-Mock",
        analyzedAt: new Date().toISOString()
    };
}
