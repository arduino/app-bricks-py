# Cloud LLM Brick

The Cloud LLM Brick provides a seamless interface to interact with cloud-based Large Language Models (LLMs) such as OpenAI's GPT, Anthropic's Claude, and Google's Gemini. It abstracts the complexity of REST APIs, enabling you to send prompts, receive responses, and maintain conversational context within your Arduino projects.

## Overview

This Brick acts as a gateway to powerful AI models hosted in the cloud. It is designed to handle the nuances of network communication, authentication, and session management. Whether you need a simple one-off answer or a continuous conversation with memory, the Cloud LLM Brick provides a unified API for different providers.

## Features

- **Multi-Provider Support**: Compatible with major LLM providers including Anthropic (Claude), OpenAI (GPT), and Google (Gemini).
- **Conversational Memory**: Built-in support for windowed history, allowing the AI to remember context from previous exchanges.
- **Streaming Responses**: Receive text chunks in real-time as they are generated, ideal for responsive user interfaces.
- **Configurable Behavior**: Customize system prompts, temperature (creativity), and request timeouts.
- **Simple API**: Unified `chat` and `chat_stream` methods regardless of the underlying model provider.

## Prerequisites

- **Internet Connection**: The board must be connected to the internet to reach the LLM provider's API.
- **API Key**: A valid API key for the chosen service (e.g., OpenAI API Key, Anthropic API Key).

## Code Example and Usage

### Basic Conversation

This example initializes the Brick with an OpenAI model and performs a simple chat interaction. 

**Note:** The API key is not hardcoded. It is retrieved automatically from the **Brick Configuration** in App Lab. A key passed as `api_key` in the constructor overrides the one in the Brick Configuration.

```python
import os
from arduino.app_bricks.cloud_llm import CloudLLM, CloudModel
from arduino.app_utils import App

# Initialize the Brick (the API key comes from the Brick Configuration)
llm = CloudLLM(
    model=CloudModel.OPENAI_GPT,
    system_prompt="You are a helpful assistant for an IoT device."
)

def simple_chat():
    # Send a prompt and print the response
    response = llm.chat("What is the capital of Italy?")
    print(f"AI: {response}")

# Run the application
App.run(simple_chat)
```

### Streaming with Memory

This example demonstrates how to enable conversational memory and process the response as a stream of tokens.

```python
from arduino.app_bricks.cloud_llm import CloudLLM, CloudModel
from arduino.app_utils import App

# Initialize with memory enabled (keeps last 10 messages)
# The API key comes from the Brick Configuration
llm = CloudLLM(
    model=CloudModel.ANTHROPIC_CLAUDE
).with_memory(max_messages=10)

def chat_loop():
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        print("AI: ", end="", flush=True)
        
        # Stream the response token by token
        for token in llm.chat_stream(user_input):
            print(token, end="", flush=True)
        print() # Newline after response

App.run(chat_loop)
```

## Configuration

The Brick is initialized with the following parameters:

| Parameter          | Type                  | Default                       | Description                                                                                                                              |
| :----------------- | :-------------------- | :---------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------- |
| `api_key`          | `str`                 | `os.getenv("API_KEY", "")`    | The authentication key for the LLM provider. **Recommended:** Set this via the **Brick Configuration** menu in App Lab instead of code. |
| `model`            | `str` \| `CloudModel` | `CloudModel.ANTHROPIC_CLAUDE` | The specific model to use. Accepts a `CloudModel` enum or its string value. String values need a provider prefix (`openai:`, `anthropic:` or `google:`, e.g. `'openai:gpt-5-mini'`); without a prefix, an OpenAI-compatible endpoint is assumed. |
| `system_prompt`    | `str`                 | `""`                          | A base instruction that defines the AI's behavior and persona.                                                                           |
| `temperature`      | `float`               | `None`                        | Controls randomness. `0.0` is deterministic, `1.0` is creative. When `None` the provider default is used and no temperature is sent. Leave it `None` with newer Claude models (Opus 4.7+, Sonnet 5+, including the default `CloudModel.ANTHROPIC_CLAUDE`), which reject any custom value with an error. |
| `reasoning_effort` | `ReasoningEffort` \| `str` \| `int` | `None`          | Default reasoning effort applied to every `chat`/`chat_stream_reasoning` call that does not pass its own.                                |
| `max_tool_loops`   | `int`                 | `8`                           | Maximum number of consecutive tool-call loops allowed during a single chat interaction.                                                  |
| `timeout`          | `int`                 | `None`                        | Maximum time (in seconds) to wait for a response.                                                                                        |
| `tools`            | `Sequence[ToolLike]`  | `None`                        | `BaseTool` objects (from `@tool` or `MCPClient.get_tools()`) or plain callables (auto-wrapped into tools).                               |
| `callbacks`        | `Any`                 | `None`                        | Optional callbacks for monitoring generation events.                                                                                     |

### Supported Models

You can select a model using the `CloudModel` enum or by passing the corresponding raw string identifier.

| Enum Constant                 | Raw String ID              | Provider Documentation                                                               |
| :---------------------------- | :------------------------- | :----------------------------------------------------------------------------------- |
| `CloudModel.ANTHROPIC_CLAUDE` | `claude-sonnet-5-5`        | [Anthropic Models](https://platform.claude.com/docs/en/about-claude/models/overview) |
| `CloudModel.OPENAI_GPT`       | `gpt-6-luna`               | [OpenAI Models](https://developers.openai.com/api/docs/models)                       |
| `CloudModel.GOOGLE_GEMINI`    | `gemini-3.5-flash-lite`    | [Google Gemini Models](https://ai.google.dev/gemini-api/docs/models)                 |

## Methods

- **`chat(message, images=None, reasoning_effort=None)`**: Sends a message and returns the complete response string. Blocks until generation is finished. `images` optionally accepts a list of image file paths or raw bytes to include in the prompt. When `reasoning_effort` is left as `None` (default) the behavior is unchanged; when set (a discrete level or an integer token budget, same values as `chat_stream_reasoning`) the model reasons with that effort but only the final answer text is returned (the chain-of-thought is not included). Requires a reasoning model.
- **`chat_stream(message, images=None)`**: Returns a generator yielding response tokens as they arrive.
- **`chat_stream_reasoning(message, images=None, reasoning_effort=None)`**: Streams both the model's reasoning (chain-of-thought) and its final answer, yielding `ReasoningChunk` and `ContentChunk` items. Supported on OpenAI-compatible, Google Gemini, and Anthropic Claude reasoning models. `reasoning_effort` accepts a discrete level (`ReasoningEffort` / `'minimal'`/`'low'`/`'medium'`/`'high'`) or an integer token budget, mapped to each provider's native knob.
- **`stop_stream()`**: Interrupts an active streaming generation.
- **`with_memory(max_messages, persistence=None, on_context_full="drop_oldest")`**: Enables history tracking. `max_messages` is the window size sent to the model; tool exchanges (the assistant message holding the tool calls and the tool results) are kept in history and count towards it. `persistence=True` enables persistence with a dedicated default database/thread; pass a `MessagePersistence` (e.g. `SQLMessagePersistence`) for full control. A turn enters the memory once the model has answered it. `on_context_full` says what happens when a request does not fit in the context window of the model: `"drop_oldest"` (default) drops the oldest whole turns from the memory, about half of its text (the providers do not report the context sizes), logs a warning and sends the request again; `"raise"` raises `ContextLengthExceededError` and leaves the memory as it is; a callable takes the messages of the memory window (oldest first, without the system prompt) and returns fewer messages to keep in their place, for example a summary of the oldest turns followed by the newest ones. The new message is never cut, and the persistence backend keeps the whole conversation.
- **`clear_memory()`**: Resets the conversation history (also deletes persisted rows for the active thread when a persistence backend is configured).

## Errors

- `ContextLengthExceededError`: raised by `chat()`, `chat_stream()` and `chat_stream_reasoning()` when the request does not fit in the context window of the model and the memory cannot make room for it: the new message alone does not fit, or `on_context_full` is `"raise"`. The request holds the system prompt, the messages in the memory window and the new message, with its images and tool results. The turn that failed is not added to the memory, and the memory is left as it was. It is a `RuntimeError`, like the other request failures.
