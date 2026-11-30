class App {
  // The controller: it listens to the user, then asks the store, the api
  // and the views to do their own jobs.

  constructor() {
    this._api = new ApiClient();
    this._user = null;
    this._store = new SessionStore(GUEST_OWNER_KEY);
    this._elements = this._findElements();
    this._sidebar = new SidebarView(this._elements.sessionList, {
      onSelect: (sessionId) => this._handleSelect(sessionId),
      onDelete: (sessionId) => this._handleDelete(sessionId),
    });
    this._chat = new ChatView(this._elements.chatLog, {
      onFeedback: (index, rating) => this._handleFeedback(index, rating),
      onSuggestion: (text) => this._handleSend(text),
    });
    this._auth = new AuthView(this._elements.authArea, {
      onCredential: (credential) => this._handleCredential(credential),
      onSignOut: () => this._handleSignOut(),
    });
    this._moodle = new MoodleView(this._elements.moodleArea, {
      onConnect: (token) => this._handleMoodleConnect(token),
      onDisconnect: () => this._handleMoodleDisconnect(),
    });
    this._moodleStatus = { enabled: false, connected: false };
    this._isSending = false;
  }

  async start() {
    this._bindEvents();
    await this._restoreLogin();
    this._renderAll();
    this._renderAuth();
    await this._refreshMoodleStatus();
    this._elements.queryInput.focus();
    await this._setUpGoogle();
  }

  // ---------- setup ----------

  _findElements() {
    const found = {};
    Object.keys(ELEMENT_IDS).forEach((name) => {
      found[name] = document.getElementById(ELEMENT_IDS[name]);
    });
    return found;
  }

  _bindEvents() {
    this._elements.chatForm.addEventListener("submit", (event) => {
      event.preventDefault();
      this._handleSend(this._elements.queryInput.value);
    });
    this._elements.newChatButton.addEventListener("click", () => this._handleNewChat());
    this._elements.menuButton.addEventListener("click", () => this._toggleSidebar());
    window.addEventListener("resize", () => this._syncSidebarToggle());
    this._syncSidebarToggle();
  }

  // ---------- login ----------

  async _restoreLogin() {
    const user = await this._api.getCurrentUser();
    this._applyUser(user);
  }

  _applyUser(user) {
    // Each person gets their own store, so chats are not mixed.
    this._user = user;
    this._store = new SessionStore(user ? user.user_id : GUEST_OWNER_KEY);
  }

  async _setUpGoogle() {
    if (!this._user) this._auth.showLoading();
    try {
      const settings = await this._api.getAuthConfig();
      if (!settings.enabled) {
        this._auth.showNotice(LOGIN_DISABLED_TEXT);
        return;
      }
      await this._auth.prepareGoogle(settings.client_id);
      this._renderAuth();
    } catch (error) {
      this._auth.showNotice(GOOGLE_LOAD_FAILED_TEXT);
    }
  }

  async _handleCredential(credential) {
    try {
      const user = await this._api.loginWithGoogle(credential);
      const guestChatsMoved = this._store.moveChatsTo(user.user_id);
      this._applyUser(user);
      this._renderAll();
      this._renderAuth();
      await this._refreshMoodleStatus();
      if (!guestChatsMoved) this._auth.showNotice(GUEST_CHAT_MIGRATION_FAILED_TEXT);
    } catch (error) {
      this._renderAuth();
      this._auth.showNotice(error.message || LOGIN_FAILED_TEXT);
    }
  }

  async _handleSignOut() {
    try {
      await this._api.logout();
    } catch (error) {
      console.warn("Could not sign out on the server:", error);
    }
    this._applyUser(null);
    this._renderAll();
    this._renderAuth();
    await this._refreshMoodleStatus();
  }

  async _refreshMoodleStatus() {
    try {
      this._moodleStatus = await this._api.getMoodleStatus();
      this._renderMoodle();
    } catch (error) {
      this._moodleStatus = { enabled: false, connected: false };
      this._renderMoodle();
      this._moodle.showNotice(MOODLE_STATUS_FAILED_TEXT);
      console.warn("Could not check Moodle connection status:", error);
    }
  }

  _renderMoodle() {
    this._moodle.render(this._moodleStatus, this._user);
  }

  async _handleMoodleConnect(token) {
    try {
      await this._api.connectMoodle(token);
      await this._refreshMoodleStatus();
    } catch (error) {
      this._moodle.showNotice(error.message || MOODLE_CONNECT_FAILED_TEXT);
    }
  }

  async _handleMoodleDisconnect() {
    try {
      await this._api.disconnectMoodle();
      await this._refreshMoodleStatus();
    } catch (error) {
      this._moodle.showNotice(error.message || REQUEST_FAILED_TEXT);
    }
  }

  // ---------- drawing ----------

  _renderAuth() {
    if (this._user) {
      this._auth.showSignedIn(this._user);
    } else {
      this._auth.showSignedOut();
    }
  }

  _renderSidebar() {
    const active = this._store.getActive();
    this._sidebar.render(this._store.getAll(), active.id);
    this._elements.chatTitle.textContent = active.title;
  }

  _renderAll() {
    this._renderSidebar();
    this._chat.showSession(this._store.getActive());
  }

  _toggleSidebar() {
    if (window.matchMedia("(max-width: 820px)").matches) {
      this._elements.sidebar.classList.toggle("open");
    } else {
      this._elements.layout.classList.toggle("sidebar-collapsed");
    }
    this._syncSidebarToggle();
  }

  _syncSidebarToggle() {
    const isMobile = window.matchMedia("(max-width: 820px)").matches;
    const isExpanded = isMobile
      ? this._elements.sidebar.classList.contains("open")
      : !this._elements.layout.classList.contains("sidebar-collapsed");
    const button = this._elements.menuButton;
    button.setAttribute("aria-expanded", String(isExpanded));
    button.setAttribute("aria-label", isExpanded ? "Hide chats" : "Show chats");
    button.textContent = isExpanded ? "Hide chats" : "Chats";
    const target = isExpanded ? this._elements.sidebarToggleSlot : this._elements.topbar;
    if (button.parentElement !== target) target.appendChild(button);
  }

  _closeSidebar() {
    this._elements.sidebar.classList.remove("open");
    this._syncSidebarToggle();
  }

  _setSending(isSending) {
    this._isSending = isSending;
    this._elements.sendButton.disabled = isSending;
    this._elements.queryInput.disabled = isSending;
    if (!isSending) this._elements.queryInput.focus();
  }

  _isActiveSession(sessionId) {
    return this._store.getActive().id === sessionId;
  }

  _describeError(error) {
    return error instanceof TypeError ? NETWORK_ERROR_TEXT : error.message;
  }

  _buildAssistantMessage(data) {
    return {
      role: ROLE_ASSISTANT,
      text: data.answer || NO_RESPONSE_TEXT,
      sources: data.sources || [],
      queryId: data.query_id === undefined ? null : data.query_id,
      escalated: Boolean(data.escalated),
      rating: RATING_NONE,
    };
  }

  // ---------- user actions ----------

  _handleNewChat() {
    this._store.createSession();
    this._renderAll();
    this._closeSidebar();
    this._elements.queryInput.focus();
  }

  _handleSelect(sessionId) {
    this._store.setActive(sessionId);
    this._renderAll();
    this._closeSidebar();
    this._elements.queryInput.focus();
  }

  _handleDelete(sessionId) {
    if (!confirm(DELETE_CONFIRM_TEXT)) return;
    this._api.clearSession(sessionId);
    this._store.deleteSession(sessionId);
    this._renderAll();
  }

  _handleFeedback(messageIndex, rating) {
    const session = this._store.getActive();
    const message = session.messages[messageIndex];
    if (!message || message.queryId === null) return;
    this._store.updateMessage(session.id, messageIndex, { rating: rating });
    this._api.sendFeedback(message.queryId, rating).catch((error) => {
      console.warn("Could not send feedback:", error);
    });
  }

  async _handleSend(rawText) {
    const text = rawText.trim();
    if (!text || this._isSending) return;

    // Remember WHICH chat asked, in case the user switches chats while waiting.
    const sessionId = this._store.getActive().id;
    this._setSending(true);
    this._elements.queryInput.value = "";

    const userMessage = { role: ROLE_USER, text: text };
    const userIndex = this._store.addMessage(sessionId, userMessage);
    this._chat.appendMessage(userMessage, userIndex);
    this._renderSidebar();
    this._chat.showLoading();

    let outcome;
    try {
      const data = await this._api.sendMessage(
        text,
        sessionId,
        this._elements.forceWebToggle.checked,
        this._elements.useMoodleToggle.checked
      );
      outcome = { data: data };
    } catch (error) {
      outcome = { error: error };
    }

    this._chat.hideLoading();
    this._setSending(false);
    if (outcome.error) {
      this._showFailure(sessionId, outcome.error);
    } else {
      this._saveAndShowAnswer(sessionId, outcome.data);
    }
  }

  _saveAndShowAnswer(sessionId, data) {
    const message = this._buildAssistantMessage(data);
    const index = this._store.addMessage(sessionId, message);
    if (this._isActiveSession(sessionId)) this._chat.appendMessage(message, index);
    this._renderSidebar();
  }

  _showFailure(sessionId, error) {
    if (this._isActiveSession(sessionId)) this._chat.appendNotice(this._describeError(error));
  }
}

document.addEventListener("DOMContentLoaded", () => new App().start());