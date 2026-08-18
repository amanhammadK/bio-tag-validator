import { z } from "zod";

export const textSchema = z.object({
    text: z.string().min(1).describe("The text to analyze for named entities"),
    language: z.string().optional().describe("Optional language hint (e.g., 'en', 'es', 'fr')"),
    model: z
        .string()
        .optional()
        .describe("The specific model variation to use (e.g., 'base', 'large')"),
    threshold: z.number().min(0).max(1).optional().describe("Confidence threshold for entities")
});
