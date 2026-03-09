(function () {
  const STEP_ORDER = ["input", "plan", "execute", "complete"];
  const STEP_META = [
    { id: "input", label: "Define", note: "Describe the outcome" },
    { id: "plan", label: "Review", note: "Inspect the routed plan" },
    { id: "execute", label: "Run", note: "Execute or guide the work" },
    { id: "complete", label: "Deliver", note: "Review outputs and savings" },
  ];

  const REVIEW_LANES = [
    { id: "budget", label: "Cost first", description: "Hold spend down and favor cheaper routing.", range: [0.35, 0.62] },
    { id: "balanced", label: "Balanced", description: "Keep quality, cost, and speed in balance.", range: [0.48, 0.82] },
    { id: "quality", label: "Quality first", description: "Pay more for stronger output quality.", range: [0.72, 1.08] },
    { id: "speed", label: "Speed first", description: "Prefer faster agents and quicker turnarounds.", range: [0.58, 0.9] },
  ];

  const REVIEW_LANE_LOOKUP = REVIEW_LANES.reduce((lookup, lane) => {
    lookup[lane.id] = lane;
    return lookup;
  }, {});

  const DIAL_MODES = REVIEW_LANES.map((lane) => lane.id);

  function parseBudgetValue(value) {
    const amount = Number(value);
    return Number.isFinite(amount) && amount > 0 ? amount : null;
  }

  function toTitleCase(value) {
    if (!value) return "";
    return value
      .replace(/[_-]/g, " ")
      .replace(/\b\w/g, (match) => match.toUpperCase());
  }

  function getReviewLane(mode) {
    return REVIEW_LANE_LOOKUP[mode] || REVIEW_LANE_LOOKUP.balanced;
  }

  function getProposalStatusTone(status) {
    if (status === "ready") return "success";
    if (status === "clarification_needed") return "warning";
    return "danger";
  }

  function toPreferenceLabel(mode) {
    return getReviewLane(mode).label;
  }

  function formatCurrency(value) {
    const amount = Number(value || 0);
    return "$" + amount.toFixed(amount >= 1 ? 2 : 4);
  }

  function truncateText(value, limit = 900) {
    if (!value) return "";
    return value.length > limit ? value.slice(0, limit) + "..." : value;
  }

  function deriveProjectName(requestText) {
    if (!requestText) return "New Build";
    const cleaned = requestText.replace(/\s+/g, " ").trim();
    if (!cleaned) return "New Build";
    return cleaned.length > 42 ? cleaned.slice(0, 42).trim() + "..." : cleaned;
  }

  async function readJson(res) {
    const text = await res.text();
    let payload = {};
    try {
      payload = text ? JSON.parse(text) : {};
    } catch (err) {
      payload = { detail: text || "Unexpected response" };
    }

    if (!res.ok) {
      const message = payload.detail || payload.error || "Request failed";
      throw new Error(message);
    }

    return payload;
  }

  const api = {
    async get(url) {
      const res = await fetch(url);
      return readJson(res);
    },
    async post(url, body) {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      return readJson(res);
    },
    async put(url, body) {
      const res = await fetch(url, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      return readJson(res);
    },
  };

  async function ensureUser(currentUserId, skillLevel) {
    if (currentUserId) return currentUserId;
    const user = await api.post("/api/users", { skill_level: skillLevel, quality_default: "balanced" });
    return user.user_id;
  }

  async function createProjectForRequest(userId, requestText, dialMode, budgetCap) {
    return api.post("/api/projects", {
      name: deriveProjectName(requestText),
      user_id: userId,
      budget_cap: budgetCap,
      weight_config: { mode: dialMode, lock_weights: false },
    });
  }

  window.NOPREPP_RUNTIME = {
    STEP_ORDER,
    STEP_META,
    REVIEW_LANES,
    REVIEW_LANE_LOOKUP,
    DIAL_MODES,
    parseBudgetValue,
    toTitleCase,
    getReviewLane,
    getProposalStatusTone,
    toPreferenceLabel,
    formatCurrency,
    truncateText,
    deriveProjectName,
    api,
    ensureUser,
    createProjectForRequest,
  };
}());
