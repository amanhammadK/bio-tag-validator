import { extractEntities } from "../src/extractor.js";

describe("Extractor Logic", () => {
    it("should mock a PER entity extraction", () => {
        const result = extractEntities({
            text: "John works at a company.",
            language: "en"
        });
        
        expect(result.entities).toHaveLength(1);
        expect(result.entities[0].text).toBe("John");
        expect(result.entities[0].type).toBe("PER");
    });

    it("should mock an ORG entity extraction", () => {
        const result = extractEntities({
            text: "Google is a big company.",
            language: "en"
        });
        
        expect(result.entities).toHaveLength(1);
        expect(result.entities[0].text).toBe("Google");
        expect(result.entities[0].type).toBe("ORG");
    });
});
