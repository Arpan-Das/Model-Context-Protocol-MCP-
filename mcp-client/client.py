import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp_types import TextContent

from groq import Groq
from dotenv import load_dotenv

load_dotenv()  # load environment variables from .env

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL = "openai/gpt-oss-120b"
# The model thinks adaptively unless told otherwise, and max_tokens caps thinking
# plus the reply, so leave room for both.
MAX_TOKENS = 5000
MAX_TOOL_TURNS = 5
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None



# ***********************************************
# 
#  Server Connection Management
# 
# ***********************************************

def server_params(server_script_path: str) -> StdioServerParameters:
    """Describe the subprocess that runs an MCP server

    Args:
        server_script_path: Path to the server script (.py or .js)
    """
    if server_script_path.endswith(".py"):
        command = sys.executable
    elif server_script_path.endswith(".js"):
        command = "node"
    else:
        raise ValueError("Server script must be a .py or .js file")

    return StdioServerParameters(command=command, args=[server_script_path])




# ***********************************************
# 
#  Query Processing Logic
# 
# ***********************************************

async def process_query(client: Client, query: str) -> str:
    """Process a query using groq and available tools"""
    if groq_client is None:
        raise RuntimeError("GROQ_API_KEY is not set")
    messages = [
        {
            "role": "user",
            "content": query
        }
    ]

    tool_list = await client.list_tools()
    available_tools = [{
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema
        }
    } for tool in tool_list.tools]

    final_text = []

    response = groq_client.chat.completions.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=messages,
        tools=available_tools
    )

    for _ in range(MAX_TOOL_TURNS):
        message = response.choices[0].message
        if message.content:
            final_text.append(message.content)

        tool_uses = message.tool_calls or []
        if not tool_uses:
            return "\n".join(final_text)

        assistant_tool_calls = []
        for tool_use in tool_uses:
            arguments = json.loads(tool_use.function.arguments)
            result = await client.call_tool(tool_use.function.name, arguments)
            final_text.append(
                f"[Calling tool {tool_use.function.name} with args {arguments}]"
            )

            tool_output = "\n".join(
                block.text
                for block in result.content
                if isinstance(block, TextContent)
            )
            if result.is_error:
                tool_output = f"Tool error: {tool_output}"

            assistant_tool_calls.append({
                "id": tool_use.id,
                "type": "function",
                "function": {
                    "name": tool_use.function.name,
                    "arguments": tool_use.function.arguments
                }
            })
            messages.append({
                "role": "tool",
                "tool_call_id": tool_use.id,
                "content": tool_output
            })

        messages.insert(
            len(messages) - len(tool_uses),
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": assistant_tool_calls
            }
        )

        # Get next response from groq
        response = groq_client.chat.completions.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            messages=messages,
            tools=available_tools
        )

    # The turn cap was hit. Keep the last response's text. If it asked for
    # more tools, say they were not run.
    final_message = response.choices[0].message
    if final_message.content:
        final_text.append(final_message.content)
    if final_message.tool_calls:
        final_text.append(f"[Stopped after {MAX_TOOL_TURNS} tool-use turns]")
    return "\n".join(final_text)




# Interactive Chat Interface



async def chat_loop(client: Client) -> None:
    """Run an interactive chat loop"""
    print("\nMCP Client Started!")
    print("Type your queries or 'quit' to exit.")

    while True:
        try:
            query = (await asyncio.to_thread(input, "\nQuery: ")).strip()
        except EOFError:
            break

        if query.lower() == 'quit':
            break

        try:
            response = await process_query(client, query)
            print("\n" + response)
        except Exception as e:
            print(f"\nError: {e}")





# Main Entry Point


async def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: uv run client.py <path_to_server_script>")
        sys.exit(1)

    async with Client(stdio_client(server_params(sys.argv[1]))) as client:
        tool_list = await client.list_tools()
        tool_names = [tool.name for tool in tool_list.tools]
        print("\nConnected to server with tools:", tool_names)

        await chat_loop(client)


if __name__ == "__main__":
    asyncio.run(main())