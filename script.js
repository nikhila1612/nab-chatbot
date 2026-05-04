const chatForm = document.getElementById("chat-form");
const userInput = document.getElementById("user-input");
const chatBox = document.getElementById("chat-box");

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function formatMessage(text) {
  let formatted = escapeHtml(text);

  // Bold text: **text**
  formatted = formatted.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");

  // Put numbered steps on new lines
  formatted = formatted.replace(/(\d+\.)/g, "<br>$1");

  // Put "Step 1:" style text on new lines
  formatted = formatted.replace(/(Step\s*\d+\s*:)/gi, "<br><strong>$1</strong>");

  // Put bullet points on new lines
  formatted = formatted.replace(/\s\*\s/g, "<br>• ");

  // Convert remaining line breaks
  formatted = formatted.replace(/\n/g, "<br>");

  // Remove extra line breaks at start
  formatted = formatted.replace(/^(<br>)+/, "");

  return formatted;
}

function addMessage(text, sender) {
  const messageDiv = document.createElement("div");
  messageDiv.classList.add("message", sender);
  messageDiv.innerHTML = formatMessage(text);
  chatBox.appendChild(messageDiv);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function useSuggestion(text) {
  userInput.value = text;
  userInput.focus();
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const message = userInput.value.trim();
  if (!message) return;

  addMessage(message, "user");
  userInput.value = "";

  addMessage("Thinking...", "bot");
  const thinkingMessage = chatBox.lastChild;

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ message: message }),
    });

    const data = await response.json();

    thinkingMessage.remove();
    addMessage(data.answer || "No response received.", "bot");
  } catch (error) {
    thinkingMessage.remove();
    addMessage(
      "Could not connect to the chatbot backend. Please check if the server is running.",
      "bot"
    );
    console.error(error);
  }
});