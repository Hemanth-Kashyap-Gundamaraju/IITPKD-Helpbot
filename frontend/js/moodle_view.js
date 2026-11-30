class MoodleView {
  constructor(container, handlers) {
    this._container = container;
    this._handlers = handlers;
  }

  render(status, user) {
    this._container.replaceChildren();
    const heading = document.createElement("p");
    heading.className = "moodle-heading";
    heading.textContent = MOODLE_LABEL;
    this._container.appendChild(heading);

    const toggle = document.getElementById(ELEMENT_IDS.useMoodleToggle);
    if (!status.connected) toggle.checked = false;
    toggle.disabled = !user || !status.enabled || !status.connected;

    if (!status.enabled) {
      this._appendNotice(MOODLE_NOT_CONFIGURED_TEXT);
    } else if (!user) {
      this._appendNotice(MOODLE_SIGN_IN_TEXT);
    } else if (status.connected) {
      const connected = document.createElement("p");
      connected.className = "moodle-status";
      connected.textContent = MOODLE_CONNECTED_LABEL + status.username;
      this._container.appendChild(connected);
      this._container.appendChild(this._makeButton(MOODLE_DISCONNECT_LABEL, () => {
        this._handlers.onDisconnect();
      }));
    } else {
      this._appendNotice(MOODLE_TOKEN_HELP_TEXT);
      const form = document.createElement("form");
      form.className = "moodle-connect-form";
      const input = document.createElement("input");
      input.type = "password";
      input.autocomplete = "off";
      input.required = true;
      input.maxLength = 2000;
      input.placeholder = MOODLE_TOKEN_LABEL;
      input.setAttribute("aria-label", MOODLE_TOKEN_LABEL);
      const button = this._makeButton(MOODLE_CONNECT_LABEL, null);
      button.type = "submit";
      form.append(input, button);
      form.addEventListener("submit", (event) => {
        event.preventDefault();
        const token = input.value;
        input.value = "";
        this._handlers.onConnect(token);
      });
      this._container.appendChild(form);
    }
  }

  showNotice(text) {
    this._appendNotice(text);
  }

  _appendNotice(text) {
    const notice = document.createElement("p");
    notice.className = "moodle-notice";
    notice.textContent = text;
    this._container.appendChild(notice);
  }

  _makeButton(text, handler) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "moodle-button";
    button.textContent = text;
    if (handler) button.addEventListener("click", handler);
    return button;
  }
}
