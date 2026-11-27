
import json
from ollama import chat


MODEL = "qwen2.5:3b"


def get_order_details(order_id: str) -> dict:
    """Retrieve order details using the order ID."""

    orders = {
        "12345": {
            "order_id": "12345",
            "status": "SHIPPED",
            "estimated_delivery": "Tomorrow",
            "total": 89.99
        },
        "67890": {
            "order_id": "67890",
            "status": "PROCESSING",
            "estimated_delivery": "Not available yet",
            "total": 49.99
        }
    }

    return orders.get(
        order_id,
        {"error": f"Order {order_id} not found"}
    )


# 1. Register available tools
available_functions = {
    "get_order_details": get_order_details
}

tools = list(available_functions.values())


# 2. Start conversation
messages = [
    {
        "role": "system",
        "content": """
        You are an e-commerce customer support agent.

        Always use get_order_details when a customer
        asks about a specific order.

        Never invent order information.
        Only report information returned by tools.
        """
    },
    {
        "role": "user",
        "content": "Where is my order #12345?"
    }
]


# 3. Ask the LLM to decide whether to call a tool
response = chat(
    model=MODEL,
    messages=messages,
    tools=tools
)

print(response.message)
# Preserve the assistant's tool-call message
messages.append(response.message)


# 4. Execute requested tool calls
for tool_call in response.message.tool_calls or []:

    function_name = tool_call.function.name
    arguments = tool_call.function.arguments

    print(f"Executing tool: {function_name}")
    print(f"Arguments: {arguments}")

    function = available_functions.get(function_name)

    if function is None:
        result = {"error": "Unknown tool"}
    else:
        try:
            result = function(**arguments)
        except Exception:
            result = {"error": "Tool execution failed"}

    # 5. Send tool result back to the LLM
    messages.append({
        "role": "tool",
        "tool_name": function_name,
        "content": json.dumps(result)
    })


# 6. Ask the LLM to generate the final answer
final_response = chat(
    model=MODEL,
    messages=messages,
    tools=tools
)

print("\nCustomer support response:")
print(final_response.message.content)
