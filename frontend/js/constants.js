// ---------------------------------------------------------------------------
// GLOBAL SETTINGS (shared by every file, like config.py)
// ---------------------------------------------------------------------------

// Where the browser saves the chats
const STORAGE_KEY_SESSIONS = "iitpkd_sessions_v1";
const STORAGE_KEY_ACTIVE_SESSION = "iitpkd_active_session_v1";

// Chat ids and titles
const SESSION_ID_PREFIX = "web_";
const SESSION_ID_START = 2;
const SESSION_ID_END = 10;
const DEFAULT_SESSION_TITLE = "New chat";
const MAX_TITLE_LENGTH = 40;
const TITLE_ELLIPSIS = "...";
const MAX_SAVED_SESSIONS = 30;

// Message roles and feedback values
const ROLE_USER = "user";
const ROLE_ASSISTANT = "assistant";
const RATING_HELPFUL = 1;
const RATING_REPORT = -1;
const RATING_NONE = 0;

// Server routes
const API_CHAT_URL = "/chat";
const API_FEEDBACK_URL = "/feedback";
const API_CLEAR_SESSION_URL = "/session/clear";
const JSON_HEADERS = { "Content-Type": "application/json" };
const FEEDBACK_PLATFORM = "web";

// Ids of the elements in index.html
const ELEMENT_IDS = {
  layout: "layout",
  sidebar: "sidebar",
  sidebarToggleSlot: "sidebar-toggle-slot",
  newChatButton: "new-chat-button",
  sessionList: "session-list",
  authArea: "auth-area",
  menuButton: "menu-button",
  topbar: "topbar",
  chatTitle: "chat-title",
  chatLog: "chat-log",
  chatForm: "chat-form",
  queryInput: "query-input",
  sendButton: "send-button",
  forceWebToggle: "force-web-toggle",
};

// Texts shown on the screen
const WELCOME_TITLE = "Ask about IIT Palakkad";
const WELCOME_TEXT =
  "Bus timings, faculty, admissions, placements, hostel rules. " +
  "Answers come from the institute website and official documents.";
const SUGGESTED_QUESTIONS = [
  "When is the next bus to Nila campus?",
  "Who is the Director of IIT Palakkad?",
  "What is the CSE average package?",
  "How do I apply for B.Tech admission?",
];
const LOADING_TEXT = "Looking this up...";
const NETWORK_ERROR_TEXT = "Could not reach the server. Please check your connection and try again.";
const REQUEST_FAILED_TEXT = "Something went wrong. Please try again.";
const NO_RESPONSE_TEXT = "No response.";
const ESCALATED_NOTE = "Sent to the right office contact";
const SOURCES_LABEL = "Sources";
const FEEDBACK_HELPFUL_LABEL = "Helpful";
const FEEDBACK_REPORT_LABEL = "Report";
const DELETE_LABEL = "Delete chat";
const DELETE_CONFIRM_TEXT = "Delete this chat?";
// ---- Login ----
const API_AUTH_CONFIG_URL = "/auth/config";
const API_AUTH_ME_URL = "/auth/me";
const API_AUTH_GOOGLE_URL = "/auth/google";
const API_AUTH_LOGOUT_URL = "/auth/logout";
const GUEST_OWNER_KEY = "guest";
const GOOGLE_WAIT_ATTEMPTS = 40;
const GOOGLE_WAIT_INTERVAL_MS = 250;
const GOOGLE_BUTTON_OPTIONS = { theme: "outline", size: "large", text: "signin_with", width: 230 };
const SIGN_IN_HINT_TEXT = "Sign in with your smail account to keep your chats separate.";
const SIGN_IN_LOADING_TEXT = "Loading sign-in...";
const SIGN_OUT_LABEL = "Sign out";
const GOOGLE_LOAD_FAILED_TEXT = "Google sign-in could not load. You can still chat as a guest.";
const LOGIN_FAILED_TEXT = "Sign-in failed. Please try again.";
const LOGIN_DISABLED_TEXT = "Sign-in is not set up on this server. You can still chat as a guest.";
const GUEST_CHAT_MIGRATION_FAILED_TEXT =
  "Some guest chats could not be moved to your account. They remain available in guest mode.";
