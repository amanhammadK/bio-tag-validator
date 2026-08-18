import { setupServer } from "../src/mcpServer.js";

describe("MCP Server", () => {
    it("should initialize without errors", () => {
        const server = setupServer();
        expect(server).toBeDefined();
    });
});
