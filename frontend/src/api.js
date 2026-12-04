
export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

let refreshPromise = null;

function readStoredSession() {
  try {
    return JSON.parse(sessionStorage.getItem("moodtunes_session") || "null");
  } catch {
    return null;
  }
}

function storeRefreshedSession(session) {
  sessionStorage.setItem("moodtunes_session", JSON.stringify(session));
  window.dispatchEvent(
    new CustomEvent("moodtunes:session-updated", { detail: session })
  );
}

async function refreshAccessToken() {
  const currentSession = readStoredSession();

  if (!currentSession?.refresh_token) {
    throw new Error("Your session has expired. Please log in again.");
  }

  if (!refreshPromise) {
    refreshPromise = (async () => {
      const response = await fetch(`${API_BASE_URL}/auth/refresh`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          refresh_token: currentSession.refresh_token,
        }),
      });

      const data = await response.json().catch(() => ({}));

      if (!response.ok || !data.access_token) {
        sessionStorage.removeItem("moodtunes_session");
        window.dispatchEvent(new Event("moodtunes:session-expired"));
        throw new Error(
          data.detail || "Your session has expired. Please log in again."
        );
      }

      const updatedSession = {
        ...currentSession,
        access_token: data.access_token,
        refresh_token: data.refresh_token || currentSession.refresh_token,
        user: data.user || currentSession.user,
      };

      storeRefreshedSession(updatedSession);
      return updatedSession.access_token;
    })().finally(() => {
      refreshPromise = null;
    });
  }

  return refreshPromise;
}

async function apiRequest(path, options = {}, accessToken = null) {
  const storedSession = readStoredSession();
  const token = storedSession?.access_token || accessToken;

  const sendRequest = (currentToken) => {
    const headers = {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    };

    if (currentToken) {
      headers.Authorization = `Bearer ${currentToken}`;
    }

    return fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
    });
  };

  let response = await sendRequest(token);

  if (
    response.status === 401 &&
    storedSession?.refresh_token &&
    path !== "/auth/refresh"
  ) {
    const refreshedToken = await refreshAccessToken();
    response = await sendRequest(refreshedToken);
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      data.detail || data.message || "The request could not be completed."
    );
  }

  return data;
}

// =========================================
// RECOMMENDATIONS
// =========================================

export async function getMoodRecommendations(mood, topN = 10) {
  const session = readStoredSession();

  const endpoint = session?.access_token
    ? `/recommendations/personalized/${encodeURIComponent(mood)}`
    : `/recommendations/mood/${encodeURIComponent(mood)}`;

  const data = await apiRequest(`${endpoint}?top_n=${topN}`);

  return data.recommendations || [];
}

export async function getMadeForYouRecommendations(topN = 10) {
  const data = await apiRequest(
    `/recommendations/made-for-you?top_n=${topN}`,
    { method: "GET" }
  );

  return data.recommendations || [];
}

// =========================================
// AUTHENTICATION
// =========================================

export async function signUp(email, password) {
  return apiRequest("/auth/signup", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export async function signIn(email, password) {
  return apiRequest("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export async function updateAccountPassword(
  currentPassword,
  newPassword,
  accessToken
) {
  return apiRequest(
    "/auth/update-password",
    {
      method: "PATCH",
      body: JSON.stringify({
        current_password: currentPassword,
        new_password: newPassword,
      }),
    },
    accessToken
  );
}

export async function deleteAccount(accessToken) {
  return apiRequest(
    "/auth/delete-account",
    { method: "DELETE" },
    accessToken
  );
}

// =========================================
// TRACK FEEDBACK
// =========================================

export async function submitTrackFeedback(trackId, feedback, accessToken) {
  if (![1, -1].includes(feedback)) {
    throw new Error("Feedback must be 1 (like) or -1 (dislike).");
  }

  return apiRequest(
    "/feedback",
    {
      method: "POST",
      body: JSON.stringify({
        track_id: String(trackId),
        feedback,
      }),
    },
    accessToken
  );
}

export async function getTrackFeedback(accessToken) {
  const data = await apiRequest("/feedback", { method: "GET" }, accessToken);

  return data.feedback || [];
}

export async function removeTrackFeedback(trackId, accessToken) {
  return apiRequest(
    `/feedback/${encodeURIComponent(trackId)}`,
    { method: "DELETE" },
    accessToken
  );
}

// =========================================
// LISTENING HISTORY
// =========================================

export async function saveListeningEvent(
  trackId,
  trackName,
  artistName,
  listenedSeconds,
  accessToken
) {
  if (!trackId) {
    throw new Error("A track ID is required to save listening history.");
  }

  if (!Number.isInteger(listenedSeconds) || listenedSeconds < 20) {
    throw new Error("Listening duration must be at least 20 seconds.");
  }

  return apiRequest(
    "/listening-history",
    {
      method: "POST",
      body: JSON.stringify({
        track_id: String(trackId),
        track_name: trackName || null,
        artist_name: artistName || null,
        listened_seconds: listenedSeconds,
      }),
    },
    accessToken
  );
}

export async function getListeningHistory(accessToken, limit = 100) {
  const safeLimit = Math.min(500, Math.max(1, Number(limit) || 100));

  const data = await apiRequest(
    `/listening-history?limit=${safeLimit}`,
    { method: "GET" },
    accessToken
  );

  return data.listening_history || [];
}

export async function clearListeningHistory(accessToken) {
  return apiRequest(
    "/listening-history",
    { method: "DELETE" },
    accessToken
  );
}

// =========================================
// SAVED TRACKS
// =========================================

export async function getSavedTracks(accessToken) {
  const data = await apiRequest(
    "/library/saved",
    { method: "GET" },
    accessToken
  );

  return data.saved_tracks || [];
}

export async function saveTrack(trackId, accessToken) {
  return apiRequest(
    "/library/saved",
    {
      method: "POST",
      body: JSON.stringify({ track_id: String(trackId) }),
    },
    accessToken
  );
}

export async function removeSavedTrack(trackId, accessToken) {
  return apiRequest(
    `/library/saved/${encodeURIComponent(trackId)}`,
    { method: "DELETE" },
    accessToken
  );
}

// =========================================
// PLAYLISTS
// =========================================

export async function getPlaylists(accessToken) {
  const data = await apiRequest(
    "/library/playlists",
    { method: "GET" },
    accessToken
  );

  return data.playlists || [];
}

export async function createPlaylist(name, accessToken, description = null) {
  return apiRequest(
    "/library/playlists",
    {
      method: "POST",
      body: JSON.stringify({ name, description }),
    },
    accessToken
  );
}

export async function renamePlaylist(playlistId, name, accessToken) {
  return apiRequest(
    `/library/playlists/${encodeURIComponent(playlistId)}`,
    {
      method: "PATCH",
      body: JSON.stringify({ name }),
    },
    accessToken
  );
}

export async function deletePlaylist(playlistId, accessToken) {
  return apiRequest(
    `/library/playlists/${encodeURIComponent(playlistId)}`,
    { method: "DELETE" },
    accessToken
  );
}

// =========================================
// PLAYLIST TRACKS
// =========================================

export async function getPlaylistTracks(playlistId, accessToken) {
  const data = await apiRequest(
    `/library/playlists/${encodeURIComponent(playlistId)}/tracks`,
    { method: "GET" },
    accessToken
  );

  return data.tracks || [];
}

export async function addTrackToPlaylist(
  playlistId,
  trackId,
  accessToken,
  position = 0
) {
  return apiRequest(
    `/library/playlists/${encodeURIComponent(playlistId)}/tracks`,
    {
      method: "POST",
      body: JSON.stringify({
        track_id: String(trackId),
        position,
      }),
    },
    accessToken
  );
}

export async function removeTrackFromPlaylist(
  playlistId,
  trackId,
  accessToken
) {
  return apiRequest(
    `/library/playlists/${encodeURIComponent(playlistId)}/tracks/${encodeURIComponent(
      trackId
    )}`,
    { method: "DELETE" },
    accessToken
  );
}

export async function reorderPlaylistTracks(
  playlistId,
  trackIds,
  accessToken
) {
  return apiRequest(
    `/library/playlists/${encodeURIComponent(playlistId)}/tracks/reorder`,
    {
      method: "PUT",
      body: JSON.stringify({ track_ids: trackIds.map(String) }),
    },
    accessToken
  );
}
