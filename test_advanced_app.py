import pytest
from unittest.mock import patch, call
from advanced_app import Conversation, LLM, main

# --- Tests for Conversation Class ---

def test_conversation_init():
    """Tests the Conversation class initialization."""
    conversation = Conversation()
    history = conversation.get_history()
    assert len(history) == 1
    assert history[0]["role"] == "system"
    assert history[0]["content"] == "You are a helpful assistant."

def test_conversation_init_with_custom_prompt():
    """Tests the Conversation class with a custom system prompt."""
    custom_prompt = "You are a pirate."
    conversation = Conversation(system_prompt=custom_prompt)
    history = conversation.get_history()
    assert len(history) == 1
    assert history[0]["role"] == "system"
    assert history[0]["content"] == custom_prompt

def test_conversation_add_message():
    """Tests adding a message to the conversation."""
    conversation = Conversation()
    conversation.add_message("user", "Hello there!")
    history = conversation.get_history()
    assert len(history) == 2
    assert history[1]["role"] == "user"
    assert history[1]["content"] == "Hello there!"

# --- Tests for LLM Class ---

def test_llm_init_mock():
    """Tests that the LLM class initializes in mock mode by default."""
    llm = LLM()
    assert llm.use_mock is True

def test_llm_init_real_disabled():
    """Tests the LLM class when trying to initialize in real mode (which is disabled)."""
    llm = LLM(use_mock=False)
    # Since the real API is commented out, it should return the disabled message.
    response = llm.get_response([])
    assert response == "Real LLM response is currently disabled."

@pytest.mark.parametrize("question, expected_response_part", [
    ("hello", "Hello! How can I help you with your advanced needs?"),
    ("what is the time?", "The current time is"),
    ("show me our history", "Our conversation has"),
    ("some other question", "This is a mock response from the advanced LLM."),
])
def test_llm_get_mock_response(question, expected_response_part):
    """Tests the different mock responses from the LLM."""
    llm = LLM(use_mock=True)
    conversation = Conversation()
    conversation.add_message("user", question)
    response = llm.get_response(conversation.get_history())
    assert expected_response_part in response

# --- Tests for main function ---

@patch('advanced_app.input', side_effect=['exit'])
@patch('builtins.print')
def test_main_exit(mock_print, mock_input):
    """Tests if the main loop exits correctly."""
    main()
    # Check if the goodbye message was printed
    mock_print.assert_any_call("Goodbye!")

@patch('advanced_app.input', side_effect=['hello', 'quit'])
@patch('builtins.print')
def test_main_single_question(mock_print, mock_input):
    """Tests a single question and answer flow in the main loop."""
    main()

    # Check for the important prints
    mock_print.assert_any_call("LLM: Hello! How can I help you with your advanced needs?")
    mock_print.assert_any_call("Goodbye!")


@patch('advanced_app.input', side_effect=['', 'quit'])
@patch('builtins.print')
def test_main_empty_input(mock_print, mock_input):
    """Tests that empty input is handled correctly."""
    main()
    # Check that we just loop again on empty input and then exit
    assert mock_input.call_count == 2
    mock_print.assert_any_call("Goodbye!")
