import os
import datetime
import json
import time

# --- OpenAI Integration ---
# To enable the real OpenAI API, you need to:
# 1. Install the openai library: pip install openai
# 2. Get an API key from https://platform.openai.com/api-keys
# 3. Set the OPENAI_API_KEY environment variable.

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
# --- End of OpenAI Integration ---

# --- Monitoring ---
class InteractionMonitor:
    """
    Records monitoring data for each LLM interaction to a log file.
    """
    def __init__(self, log_file: str = "monitoring_log.jsonl"):
        self.log_file = log_file

    def record(self, prompt_history: list, response_content: str, latency: float, usage: dict):
        """
        Records a single interaction to the log file.
        """
        log_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "prompt_history": prompt_history,
            "response": response_content,
            "latency_seconds": round(latency, 4),
            "usage": usage,
        }
        try:
            with open(self.log_file, "a") as f:
                f.write(json.dumps(log_entry) + "\n")
        except IOError as e:
            print(f"Warning: Could not write to log file {self.log_file}. Error: {e}")

# --- End of Monitoring ---


class Conversation:
    """
    Manages the conversation history.
    """
    def __init__(self, system_prompt: str = "You are a helpful assistant."):
        self.history = [{"role": "system", "content": system_prompt}]

    def add_message(self, role: str, content: str):
        """Adds a message to the conversation history."""
        self.history.append({"role": role, "content": content})

    def get_history(self):
        """Returns the full conversation history."""
        return self.history

class LLM:
    """
    A wrapper for the Language Model.
    It can use a mock response or a real LLM API.
    """
    def __init__(self, use_mock: bool = True):
        self.use_mock = use_mock
        self.client = None

        if not self.use_mock:
            if not OPENAI_AVAILABLE:
                print("Warning: `openai` library not found. Please run `pip install openai`. Falling back to mock responses.")
                self.use_mock = True
            else:
                # Initialize the OpenAI client
                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    print("Warning: OPENAI_API_KEY environment variable not set. Falling back to mock responses.")
                    self.use_mock = True
                else:
                    self.client = OpenAI(api_key=api_key)

    def get_response(self, conversation_history: list) -> dict:
        """
        Gets a response from the LLM.
        Returns a dictionary with 'content' and 'usage'.
        """
        if self.use_mock or not self.client:
            return self._get_mock_response(conversation_history)
        else:
            try:
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=conversation_history
                )
                usage_data = response.usage
                return {
                    "content": response.choices[0].message.content,
                    "usage": {
                        "prompt_tokens": usage_data.prompt_tokens,
                        "completion_tokens": usage_data.completion_tokens,
                        "total_tokens": usage_data.total_tokens,
                    }
                }
            except Exception as e:
                error_message = f"An error occurred with the OpenAI API: {e}"
                return {
                    "content": error_message,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                }


    def _get_mock_response(self, conversation_history: list) -> dict:
        """
        Generates a mock response for testing purposes.
        Returns a dictionary with 'content' and 'usage'.
        """
        last_user_message = ""
        prompt_text = ""
        for message in conversation_history:
            prompt_text += message['content'] + " "
            if message['role'] == 'user':
                last_user_message = message['content'].lower()

        response_content = "This is a mock response from the advanced LLM. The real API is disabled."
        if "hello" in last_user_message:
            response_content = "Hello! How can I help you with your advanced needs?"
        elif "time" in last_user_message:
            response_content = f"The current time is {datetime.datetime.now().strftime('%H:%M:%S')}."
        elif "history" in last_user_message:
            response_content = f"Our conversation has {len(conversation_history)} messages so far."

        # Simulate token usage
        prompt_tokens = len(prompt_text.split())
        completion_tokens = len(response_content.split())

        return {
            "content": response_content,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        }

def main():
    """
    Main function to run the advanced LLM CLI application.
    """
    print("Advanced LLM CLI Application")
    print("-----------------------------")
    print("This app has conversation history and can be connected to a real LLM.")
    print("Monitoring is enabled. Interactions will be logged to 'monitoring_log.jsonl'.")
    print('Type "exit" or "quit" to end the application.')

    # Set use_mock to False to try to use the real OpenAI API.
    llm = LLM(use_mock=False)
    conversation = Conversation()
    monitor = InteractionMonitor()

    while True:
        try:
            question = input("\nYou: ")
            if question.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break

            if not question.strip():
                continue

            conversation.add_message("user", question)
            
            prompt_history = conversation.get_history()

            start_time = time.time()
            llm_response = llm.get_response(prompt_history)
            end_time = time.time()

            latency = end_time - start_time
            response_content = llm_response["content"]
            usage = llm_response["usage"]

            monitor.record(
                prompt_history=prompt_history,
                response_content=response_content,
                latency=latency,
                usage=usage
            )

            conversation.add_message("assistant", response_content)

            print(f"LLM: {response_content}")

        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

if __name__ == "__main__":
    main()
