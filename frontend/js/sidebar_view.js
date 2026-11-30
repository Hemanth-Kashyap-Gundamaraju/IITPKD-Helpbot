class SidebarView {
  // Draws the list of chats. It does not save or fetch anything:
  // when you click, it just tells the App through the handlers.

  constructor(listElement, handlers) {
    this._list = listElement;
    this._handlers = handlers;
  }

  render(sessions, activeId) {
    this._list.replaceChildren();
    sessions.forEach((session) => {
      this._list.appendChild(this._buildRow(session, session.id === activeId));
    });
  }

  _buildRow(session, isActive) {
    const row = document.createElement("div");
    row.className = isActive ? "session-row active" : "session-row";
    row.append(this._buildOpenButton(session), this._buildDeleteButton(session));
    return row;
  }

  _buildOpenButton(session) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "session-open";
    button.textContent = session.title;
    button.addEventListener("click", () => this._handlers.onSelect(session.id));
    return button;
  }

  _buildDeleteButton(session) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "session-delete";
    button.textContent = "\u00d7";
    button.title = DELETE_LABEL;
    button.setAttribute("aria-label", DELETE_LABEL);
    button.addEventListener("click", () => this._handlers.onDelete(session.id));
    return button;
  }
}