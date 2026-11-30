// Turns the bot's plain text into safe HTML (bold, code, links, bullet lists).
// All text is escaped FIRST, so nothing typed by anyone can run as code.

const LIST_MARKERS = ["- ", "* "];
const LIST_MARKER_LENGTH = 2;

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function _wrapInlineCode(html) {
  return html.replace(/`([^`]+)`/g, "<code>$1</code>");
}

function _wrapBold(html) {
  return html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function _linkifyUrls(html) {
  return html.replace(
    /(https?:\/\/[^\s<]+)/g,
    '<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>'
  );
}

function _isListLine(line) {
  return LIST_MARKERS.some((marker) => line.startsWith(marker));
}

function _linesToHtml(html) {
  const output = [];
  let insideList = false;

  html.split("\n").forEach((line) => {
    const trimmed = line.trim();
    if (_isListLine(trimmed)) {
      if (!insideList) { output.push("<ul>"); insideList = true; }
      output.push(`<li>${trimmed.slice(LIST_MARKER_LENGTH)}</li>`);
      return;
    }
    if (insideList) { output.push("</ul>"); insideList = false; }
    if (trimmed) output.push(`<p>${trimmed}</p>`);
  });

  if (insideList) output.push("</ul>");
  return output.join("");
}

function renderMarkdown(text) {
  let html = escapeHtml(text || "");
  html = _wrapInlineCode(html);
  html = _wrapBold(html);
  html = _linkifyUrls(html);
  return _linesToHtml(html);
}