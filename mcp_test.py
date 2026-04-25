import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Load .env from backend directory
env_path = Path(__file__).parent / "backend" / ".env"
load_dotenv(env_path)

print(f"POLYGON_API_KEY loaded: {'Yes' if os.getenv('POLYGON_API_KEY') else 'No'}")

async def test_tool_execution():
    server_params = StdioServerParameters(
        command="python",
        args=["backend/polygon_server.py"],
        env={**os.environ, "POLYGON_API_KEY": os.getenv("POLYGON_API_KEY", "")}
    )

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                print("Calling get_company_financials for AAPL...")
                result = await session.call_tool(
                    name="get_company_financials",
                    arguments={"ticker": "AAPL"}
                )

                data = result.content[0].text
                print(f"Success! Data (first 300 chars):\n{data[:300]}")

    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    asyncio.run(test_tool_execution())
