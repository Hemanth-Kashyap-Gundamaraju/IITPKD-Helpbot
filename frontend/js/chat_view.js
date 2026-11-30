class ChatView {
  // Draws the messages of one chat. It does not save or fetch anything.

  constructor(logElement, handlers) {
    this._log = logElement;
    this._handlers = handlers;
    this._loadingRow = null;
  }

  // ---------- public methods ----------

  showSession(session) {
    this._log.replaceChildren();
    this._loadingRow = null;
    if (session.messages.length === 0) {
      this._log.appendChild(this._buildWelcome());
      return;
    }
    session.messages.forEach((message, index) => {
      this._log.appendChild(this._buildMessageRow(message, index));
    });
    this.scrollToBottom();
  }

  appendMessage(message, index) {
    this._removeWelcome();
    this._log.appendChild(this._buildMessageRow(message, index));
    this.scrollToBottom();
  }

  appendNotice(text) {
    const row = this._makeElement("div", "message-row");
    row.appendChild(this._makeElement("p", "notice", text));
    this._log.appendChild(row);
    this.scrollToBottom();
  }

  showLoading() {
    this.hideLoading();
    this._loadingRow = this._makeElement("div", "message-row loading", LOADING_TEXT);
    this._log.appendChild(this._loadingRow);
    this.scrollToBottom();
  }

  hideLoading() {
    if (!this._loadingRow) return;
    this._loadingRow.remove();
    this._loadingRow = null;
  }

  scrollToBottom() {
    this._log.scrollTop = this._log.scrollHeight;
  }

  // ---------- private helpers ----------

  _makeElement(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  _isHttpUrl(url) {
    return /^https?:\/\//i.test(url);
  }

  _removeWelcome() {
    const welcome = this._log.querySelector(".welcome");
    if (welcome) welcome.remove();
  }

  _buildWelcome() {
    const box = this._makeElement("div", "welcome");
    box.appendChild(this._makeElement("h2", "", WELCOME_TITLE));
    box.appendChild(this._makeElement("p", "", WELCOME_TEXT));
    box.appendChild(this._buildSuggestions());
    return box;
  }

  _buildSuggestions() {
    const list = this._makeElement("ul", "suggestions");
    SUGGESTED_QUESTIONS.forEach((question) => {
      const item = document.createElement("li");
      const button = this._makeElement("button", "suggestion-button", question);
      button.type = "button";
      button.addEventListener("click", () => this._handlers.onSuggestion(question));
      item.appendChild(button);
      list.appendChild(item);
    });
    return list;
  }

  _buildMessageRow(message, index) {
    const row = this._makeElement("div", `message-row ${message.role}`);
    row.appendChild(this._buildBody(message));
    if (message.role !== ROLE_ASSISTANT) return row;

    const sources = this._buildSources(message.sources || []);
    if (sources) row.appendChild(sources);
    const footer = this._buildFooter(message, index);
    if (footer) row.appendChild(footer);
    return row;
  }

  _buildBody(message) {
    const body = this._makeElement("div", "message-body");
    if (message.role === ROLE_USER) {
      body.textContent = message.text;
    } else {
      body.innerHTML = renderMarkdown(message.text);
    }
    return body;
  }

  _buildSources(sources) {
    const safeSources = sources.filter((url) => this._isHttpUrl(url));
    if (safeSources.length === 0) return null;

    const details = this._makeElement("details", "sources");
    details.appendChild(this._makeElement("summary", "", `${SOURCES_LABEL} (${safeSources.length})`));
    const list = this._makeElement("div", "sources-list");
    safeSources.forEach((url) => {
      const link = this._makeElement("a", "", url);
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      list.appendChild(link);
    });
    details.appendChild(list);
    return details;
  }

  _buildFooter(message, index) {
    const footer = this._makeElement("div", "message-footer");
    if (message.escalated) {
      footer.appendChild(this._makeElement("span", "office-note", ESCALATED_NOTE));
    }
    if (message.queryId !== null && message.queryId !== undefined) {
      this._addFeedbackButtons(footer, message, index);
    }
    return footer.children.length > 0 ? footer : null;
  }

  _buildFeedbackButton(label) {
    const button = this._makeElement("button", "feedback-button", label);
    button.type = "button";
    return button;
  }

  _addFeedbackButtons(footer, message, index) {
    const helpful = this._buildFeedbackButton(FEEDBACK_HELPFUL_LABEL);
    const report = this._buildFeedbackButton(FEEDBACK_REPORT_LABEL);
    this._markRating(helpful, report, message.rating);
    helpful.addEventListener("click", () => this._sendRating(index, RATING_HELPFUL, helpful, report));
    report.addEventListener("click", () => this._sendRating(index, RATING_REPORT, helpful, report));
    footer.append(helpful, report);
  }

  _sendRating(index, rating, helpful, report) {
    this._handlers.onFeedback(index, rating);
    this._markRating(helpful, report, rating);
  }

  _markRating(helpful, report, rating) {
    helpful.classList.toggle("active", rating === RATING_HELPFUL);
    report.classList.toggle("active", rating === RATING_REPORT);
  }
}