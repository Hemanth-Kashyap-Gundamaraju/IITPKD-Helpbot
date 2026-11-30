class ApiClient {
  // Talks to the FastAPI routes. When we add login, the login token
  // gets added in _postJson() and nowhere else.

  async _postJson(url, body) {
    const response = await fetch(url, {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify(body),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || data.message || REQUEST_FAILED_TEXT);
    }
    return data;
  }

  sendMessage(text, sessionId, forceWeb, useMoodle = false) {
    return this._postJson(API_CHAT_URL, {
      message: text,
      session_id: sessionId,
      force_web: forceWeb,
      use_moodle: useMoodle,
    });
  }

  sendFeedback(queryId, rating) {
    return this._postJson(API_FEEDBACK_URL, {
      query_id: queryId,
      rating: rating,
      platform: FEEDBACK_PLATFORM,
    });
  }

  async clearSession(sessionId) {
    try {
      await this._postJson(API_CLEAR_SESSION_URL, { session_id: sessionId });
    } catch (error) {
      console.warn("Could not clear bot memory for this chat:", error);
    }
  }
    async _getJson(url) {
    const response = await fetch(url);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || data.message || REQUEST_FAILED_TEXT);
    }
    return data;
  }

  getAuthConfig() {
    return this._getJson(API_AUTH_CONFIG_URL);
  }

  async getCurrentUser() {
    try {
      const data = await this._getJson(API_AUTH_ME_URL);
      return data.user || null;
    } catch (error) {
      return null;
    }
  }

  async loginWithGoogle(credential) {
    const data = await this._postJson(API_AUTH_GOOGLE_URL, { credential: credential });
    return data.user;
  }

  logout() {
    return this._postJson(API_AUTH_LOGOUT_URL, {});
  }

  getMoodleStatus() {
    return this._getJson(API_MOODLE_STATUS_URL);
  }

  connectMoodle(token) {
    return this._postJson(API_MOODLE_CONNECT_URL, { token: token });
  }

  disconnectMoodle() {
    return this._postJson(API_MOODLE_DISCONNECT_URL, {});
  }
}