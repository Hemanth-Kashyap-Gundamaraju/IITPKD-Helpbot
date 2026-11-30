class SessionStore {
  // Saves and loads chats in the browser. When we add login, ONLY this
  // file changes (it will save on the server instead).

  constructor(ownerKey) {
    this._ownerKey = ownerKey || GUEST_OWNER_KEY;
    this._sessions = this._loadSessions();
    this._activeId = this._loadActiveId();
    this._ensureValidActiveSession();
  }

  // Guests keep the old keys, so chats made before login stay visible.
  _storageKey(baseKey) {
    if (this._ownerKey === GUEST_OWNER_KEY) return baseKey;
    return `${baseKey}:${this._ownerKey}`;
  }

  // ---------- private helpers ----------

  _loadSessions() {
    try {
      const raw = localStorage.getItem(this._storageKey(STORAGE_KEY_SESSIONS));
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (error) {
      return [];
    }
  }

  _loadActiveId() {
    try {
      return localStorage.getItem(this._storageKey(STORAGE_KEY_ACTIVE_SESSION));
    } catch (error) {
      return null;
    }
  }

  _saveAll() {
    try {
      localStorage.setItem(this._storageKey(STORAGE_KEY_SESSIONS), JSON.stringify(this._sessions));
      localStorage.setItem(this._storageKey(STORAGE_KEY_ACTIVE_SESSION), this._activeId || "");
      return true;
    } catch (error) {
      console.error("Could not save chats:", error);
      return false;
    }
  }

  _makeSessionId() {
    return SESSION_ID_PREFIX + Math.random().toString(36).slice(SESSION_ID_START, SESSION_ID_END);
  }

  _buildEmptySession() {
    const now = Date.now();
    return {
      id: this._makeSessionId(),
      title: DEFAULT_SESSION_TITLE,
      createdAt: now,
      updatedAt: now,
      messages: [],
    };
  }

  _makeTitle(text) {
    const clean = text.trim().replace(/\s+/g, " ");
    if (clean.length <= MAX_TITLE_LENGTH) return clean;
    return clean.slice(0, MAX_TITLE_LENGTH).trimEnd() + TITLE_ELLIPSIS;
  }

  _findEmptySession() {
    return this._sessions.find((session) => session.messages.length === 0) || null;
  }

  _trimOldSessions() {
    while (this._sessions.length > MAX_SAVED_SESSIONS) {
      const removable = this._sessions.filter((session) => session.id !== this._activeId);
      const oldest = removable.reduce((a, b) => (a.updatedAt <= b.updatedAt ? a : b));
      this._sessions = this._sessions.filter((session) => session.id !== oldest.id);
    }
  }

  _ensureValidActiveSession() {
    if (this.getById(this._activeId)) return true;
    const newest = this.getAll()[0];
    if (newest) {
      this._activeId = newest.id;
    } else {
      const fresh = this._buildEmptySession();
      this._sessions.push(fresh);
      this._activeId = fresh.id;
    }
    return this._saveAll();
  }

  // ---------- public methods ----------

  getAll() {
    return [...this._sessions].sort((a, b) => b.updatedAt - a.updatedAt);
  }

  getById(sessionId) {
    return this._sessions.find((session) => session.id === sessionId) || null;
  }

  getActive() {
    return this.getById(this._activeId);
  }

  moveChatsTo(ownerKey) {
    if (ownerKey === this._ownerKey) return true;

    const chats = this._sessions.filter((session) => session.messages.length > 0);
    if (chats.length === 0) return true;

    const target = new SessionStore(ownerKey);
    const targetIds = new Set(target._sessions.map((session) => session.id));
    target._sessions.push(...chats.filter((session) => !targetIds.has(session.id)));

    const activeChat = chats.find((session) => session.id === this._activeId);
    if (activeChat) target._activeId = activeChat.id;
    target._trimOldSessions();
    if (!target._saveAll()) return false;

    const retainedIds = new Set(target._sessions.map((session) => session.id));
    const movedIds = new Set(chats.filter((session) => retainedIds.has(session.id)).map((session) => session.id));
    this._sessions = this._sessions.filter((session) => !movedIds.has(session.id));
    if (movedIds.has(this._activeId)) this._activeId = null;

    const sourceSaved = this._ensureValidActiveSession();
    return sourceSaved && movedIds.size === chats.length;
  }

  setActive(sessionId) {
    if (!this.getById(sessionId)) return;
    this._activeId = sessionId;
    this._saveAll();
  }

  createSession() {
    // Re-use a blank chat instead of piling up empty ones.
    const blank = this._findEmptySession();
    if (blank) {
      this._activeId = blank.id;
      this._saveAll();
      return blank;
    }
    const fresh = this._buildEmptySession();
    this._sessions.push(fresh);
    this._activeId = fresh.id;
    this._trimOldSessions();
    this._saveAll();
    return fresh;
  }

  addMessage(sessionId, message) {
    const session = this.getById(sessionId);
    if (!session) return -1;
    session.messages.push(message);
    session.updatedAt = Date.now();
    if (message.role === ROLE_USER && session.title === DEFAULT_SESSION_TITLE) {
      session.title = this._makeTitle(message.text);
    }
    this._saveAll();
    return session.messages.length - 1;
  }

  updateMessage(sessionId, messageIndex, changes) {
    const session = this.getById(sessionId);
    if (!session || !session.messages[messageIndex]) return;
    Object.assign(session.messages[messageIndex], changes);
    this._saveAll();
  }

  deleteSession(sessionId) {
    this._sessions = this._sessions.filter((session) => session.id !== sessionId);
    if (this._activeId === sessionId) this._activeId = null;
    this._ensureValidActiveSession();
    this._saveAll();
  }

}