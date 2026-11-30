class AuthView {
  // Draws the sign-in button or the "signed in as" box. It does not call
  // the server: it tells the App through the handlers.

  constructor(container, handlers) {
    this._container = container;
    this._handlers = handlers;
    this._isGoogleReady = false;
    this._isLoading = false;
  }

  async prepareGoogle(clientId) {
    await this._waitForGoogle();
    window.google.accounts.id.initialize({
      client_id: clientId,
      callback: (response) => this._handlers.onCredential(response.credential),
    });
    this._isGoogleReady = true;
  }

  showSignedOut() {
    this._container.replaceChildren();
    this._isLoading = false;
    if (!this._isGoogleReady) return;
    this._container.appendChild(this._makeElement("p", "auth-hint", SIGN_IN_HINT_TEXT));
    const holder = this._makeElement("div", "auth-button-holder");
    this._container.appendChild(holder);
    window.google.accounts.id.renderButton(holder, GOOGLE_BUTTON_OPTIONS);
  }

  showLoading() {
    this._container.replaceChildren();
    this._isLoading = true;
    this._container.appendChild(this._makeElement("p", "auth-hint", SIGN_IN_LOADING_TEXT));
  }

  showSignedIn(user) {
    this._container.replaceChildren();
    this._isLoading = false;
    const box = this._makeElement("div", "auth-user");
    box.appendChild(this._makeElement("span", "auth-name", user.name || user.email));
    box.appendChild(this._makeElement("span", "auth-email", user.email));
    box.appendChild(this._buildSignOutButton());
    this._container.appendChild(box);
  }

  showNotice(text) {
    if (this._isLoading) {
      this._container.replaceChildren();
      this._isLoading = false;
    }
    this._container.appendChild(this._makeElement("p", "auth-notice", text));
  }

  // ---------- private helpers ----------

  _makeElement(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  _buildSignOutButton() {
    const button = this._makeElement("button", "auth-sign-out", SIGN_OUT_LABEL);
    button.type = "button";
    button.addEventListener("click", () => this._handlers.onSignOut());
    return button;
  }

  _isGoogleLoaded() {
    return Boolean(window.google && window.google.accounts && window.google.accounts.id);
  }

  _waitForGoogle() {
    // Google's script loads in the background, so we check every 250 ms.
    return new Promise((resolve, reject) => {
      let attempts = 0;
      const timer = setInterval(() => {
        attempts += 1;
        if (this._isGoogleLoaded()) {
          clearInterval(timer);
          resolve();
        } else if (attempts >= GOOGLE_WAIT_ATTEMPTS) {
          clearInterval(timer);
          reject(new Error(GOOGLE_LOAD_FAILED_TEXT));
        }
      }, GOOGLE_WAIT_INTERVAL_MS);
    });
  }
}