
import { useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import {
  Home, Compass, Heart, Clock3, Settings, Search,
  Play, ChevronRight, ChevronDown, Music2, Sparkles, Menu, X,
  Headphones, Sun, Leaf, CloudRain, Zap, MoonStar,
  Library, Bookmark, SlidersHorizontal, Plus, ListMusic, Trash2, ArrowLeft, Pencil, ChevronUp, Check,
  Mail, Lock, Eye, EyeOff, LogOut, ArrowRight, ThumbsDown,
} from "lucide-react";
import {
  API_BASE_URL,
  getMoodRecommendations,
  getMadeForYouRecommendations,
  submitTrackFeedback,
  getTrackFeedback,
  removeTrackFeedback,
  signIn,
  signUp,
  updateAccountPassword,
  deleteAccount,
  getSavedTracks,
  saveTrack,
  removeSavedTrack,
  getPlaylists,
  createPlaylist as createPlaylistRequest,
  renamePlaylist as renamePlaylistRequest,
  deletePlaylist as deletePlaylistRequest,
  getPlaylistTracks,
  addTrackToPlaylist,
  removeTrackFromPlaylist,
  reorderPlaylistTracks,
  saveListeningEvent,
  getListeningHistory,
} from "./api";


let spotifyIframeApiPromise = null;

function loadSpotifyIframeApi() {
  if (typeof window === "undefined") {
    return Promise.reject(new Error("Spotify player is only available in the browser."));
  }

  if (window.__moodTunesSpotifyIframeAPI) {
    return Promise.resolve(window.__moodTunesSpotifyIframeAPI);
  }

  if (spotifyIframeApiPromise) return spotifyIframeApiPromise;

  spotifyIframeApiPromise = new Promise((resolve, reject) => {
    const previousCallback = window.onSpotifyIframeApiReady;

    window.onSpotifyIframeApiReady = (api) => {
      window.__moodTunesSpotifyIframeAPI = api;
      if (typeof previousCallback === "function") previousCallback(api);
      resolve(api);
    };

    let script = document.getElementById("spotify-iframe-api-script");
    if (!script) {
      script = document.createElement("script");
      script.id = "spotify-iframe-api-script";
      script.src = "https://open.spotify.com/embed/iframe-api/v1";
      script.async = true;
      script.onerror = () => {
        spotifyIframeApiPromise = null;
        reject(new Error("Could not load Spotify's embedded player."));
      };
      document.body.appendChild(script);
    }
  });

  return spotifyIframeApiPromise;
}

function SpotifyEmbedPlayer({ trackId, trackName, onQualifiedListen, onError }) {
  const mountRef = useRef(null);
  const listeningRef = useRef({
    playingURI: null,
    lastPosition: null,
    accumulatedMs: 0,
    qualified: false,
  });
  const qualifiedCallbackRef = useRef(onQualifiedListen);
  const errorCallbackRef = useRef(onError);

  useEffect(() => {
    qualifiedCallbackRef.current = onQualifiedListen;
    errorCallbackRef.current = onError;
  }, [onQualifiedListen, onError]);

  useEffect(() => {
    let cancelled = false;
    let controller = null;
    let controllerDestroyed = false;
    let playerMount = null;

    const destroyControllerSafely = (instance) => {
      if (!instance || controllerDestroyed) return;
      controllerDestroyed = true;

      try {
        instance.destroy();
      } catch (error) {
        // Spotify may already have detached its iframe during teardown.
        // Do not let a duplicate DOM removal crash the React application.
        if (error?.name !== "NotFoundError") {
          console.warn("Spotify player cleanup warning:", error);
        }
      }
    };

    async function createPlayer() {
      try {
        const iframeAPI = await loadSpotifyIframeApi();
        if (cancelled || !mountRef.current) return;

        // Spotify manages the iframe DOM itself. Give it a dedicated node
        // that React does not reconcile as part of this component's children.
        playerMount = document.createElement("div");
        playerMount.className = "min-h-[80px] w-full";
        mountRef.current.appendChild(playerMount);

        iframeAPI.createController(
          playerMount,
          {
            uri: `spotify:track:${trackId}`,
            width: "100%",
            height: "80",
          },
          (embedController) => {
            if (cancelled) {
              destroyControllerSafely(embedController);
              return;
            }

            controller = embedController;

            embedController.addListener("playback_started", (event) => {
              const playingURI = event?.data?.playingURI || `spotify:track:${trackId}`;
              listeningRef.current = {
                playingURI,
                lastPosition: null,
                accumulatedMs: 0,
                qualified: false,
              };
            });

            embedController.addListener("playback_update", (event) => {
              const data = event?.data || {};
              const expectedURI = `spotify:track:${trackId}`;
              const playingURI = data.playingURI || expectedURI;

              if (playingURI !== expectedURI) {
                listeningRef.current.lastPosition = null;
                return;
              }

              const state = listeningRef.current;
              if (state.playingURI !== playingURI) {
                state.playingURI = playingURI;
                state.lastPosition = null;
                state.accumulatedMs = 0;
                state.qualified = false;
              }

              if (data.isPaused || data.isBuffering) {
                state.lastPosition = null;
                return;
              }

              const position = Number(data.position);
              if (!Number.isFinite(position)) return;

              if (state.lastPosition !== null) {
                const delta = position - state.lastPosition;
                // Only count normal forward playback progress. A seek, track jump,
                // or delayed event must not count as listened time.
                if (delta > 0 && delta <= 5000) {
                  state.accumulatedMs += delta;
                }
              }
              state.lastPosition = position;

              if (!state.qualified && state.accumulatedMs >= 20000) {
                state.qualified = true;
                qualifiedCallbackRef.current?.({
                  trackId,
                  trackName,
                  listenedMs: state.accumulatedMs,
                });
              }
            });
          }
        );
      } catch (error) {
        if (!cancelled) errorCallbackRef.current?.(error);
      }
    }

    createPlayer();

    return () => {
      cancelled = true;
      destroyControllerSafely(controller);

      // Remove only the dedicated Spotify mount node, not nodes React owns.
      if (playerMount?.parentNode) {
        playerMount.parentNode.removeChild(playerMount);
      }
    };
  }, [trackId, trackName]);

  return <div ref={mountRef} className="min-h-[80px] w-full" aria-label={`Spotify player for ${trackName}`} />;
}


function getReadableAuthError(error, mode = "login") {
  const extractMessage = (value, depth = 0) => {
    if (depth > 4 || value == null) return "";
    if (typeof value === "string") return value.trim();
    if (Array.isArray(value)) {
      return value.map((item) => extractMessage(item, depth + 1)).filter(Boolean).join(" ");
    }
    if (typeof value === "object") {
      const keys = ["message", "msg", "detail", "error_description", "error", "hint"];
      for (const key of keys) {
        const result = extractMessage(value[key], depth + 1);
        if (result) return result;
      }
    }
    return "";
  };

  const candidates = [
    error?.response?.data,
    error?.data,
    error?.detail,
    error?.message,
    error,
  ];

  let message = "";
  for (const candidate of candidates) {
    message = extractMessage(candidate);
    if (message && message !== "[object Object]") break;
    message = "";
  }

  const normalized = message.toLowerCase();
  if (
    normalized.includes("invalid login credentials") ||
    normalized.includes("invalid email or password") ||
    normalized.includes("email or password") ||
    normalized.includes("user not found") ||
    normalized.includes("invalid password") ||
    error?.status === 401 ||
    error?.status === 400
  ) {
    return "Invalid email or password. Please try again.";
  }

  if (normalized.includes("email not confirmed")) {
    return "Please verify your email address before logging in.";
  }
  if (normalized.includes("already registered") || normalized.includes("user already exists")) {
    return "An account with this email already exists. Please log in instead.";
  }
  if (normalized.includes("password") && normalized.includes("at least")) {
    return message;
  }

  if (message) return message;
  return mode === "signup"
    ? "We couldn't create your account. Please check your details and try again."
    : "Unable to log in right now. Please check your details and try again.";
}

const moods = [
  { name: "Happy", icon: Sun, description: "Brighten your day", color: "from-yellow-400/20 to-orange-500/5" },
  { name: "Calm", icon: Leaf, description: "Slow down and relax", color: "from-emerald-400/20 to-teal-500/5" },
  { name: "Sad", icon: CloudRain, description: "Feel every emotion", color: "from-blue-400/20 to-indigo-500/5" },
  { name: "Energetic", icon: Zap, description: "Get your energy up", color: "from-pink-500/20 to-rose-500/5" },
  { name: "Focus", icon: MoonStar, description: "Find your flow", color: "from-violet-400/20 to-purple-500/5" },
];

const navItems = [
  { label: "Discover", icon: Home },
  { label: "Made for You", icon: Sparkles },
  { label: "Explore", icon: Compass },
  { label: "Your Library", icon: Library },
];

const spaceItems = [
  { label: "Recently Played", icon: Clock3 },
  { label: "Settings", icon: Settings },
];

const gradients = [
  "from-purple-600 to-blue-950",
  "from-orange-400 to-pink-700",
  "from-slate-500 to-indigo-950",
  "from-cyan-500 to-blue-950",
  "from-rose-400 to-orange-700",
  "from-teal-500 to-slate-900",
];

function readStorage(key) {
  try {
    return JSON.parse(localStorage.getItem(key) || "[]");
  } catch {
    return [];
  }
}

function getUserStorageKey(userId, dataKey) {
  return `moodtunes_${userId}_${dataKey}`;
}

function App() {
  const [page, setPage] = useState("Discover");
  const [selectedMood, setSelectedMood] = useState("Happy");
  const [songs, setSongs] = useState([]);
  const [madeForYouSongs, setMadeForYouSongs] = useState([]);
  const [madeForYouLoading, setMadeForYouLoading] = useState(false);
  const [madeForYouError, setMadeForYouError] = useState("");
  const [trackFeedback, setTrackFeedback] = useState({});
  const [feedbackMessage, setFeedbackMessage] = useState("");
  const [similarSongs, setSimilarSongs] = useState([]);
  const [songArtwork, setSongArtwork] = useState({});

  // Music collections are loaded only after we know which authenticated user owns them.
  const [likedSongs, setLikedSongs] = useState([]);
  const [savedSongs, setSavedSongs] = useState([]);
  const [playlists, setPlaylists] = useState([]);
  const [storageUserId, setStorageUserId] = useState(null);
  const [libraryLoading, setLibraryLoading] = useState(false);
  const [libraryMessage, setLibraryMessage] = useState("");
  const [selectedPlaylistId, setSelectedPlaylistId] = useState(null);
  const [editingPlaylist, setEditingPlaylist] = useState(false);
  const [playlistNameDraft, setPlaylistNameDraft] = useState("");
  const [newPlaylistName, setNewPlaylistName] = useState("");
  const [showCreatePlaylist, setShowCreatePlaylist] = useState(false);
  const [recentlyPlayed, setRecentlyPlayed] = useState([]);
  const [recentHistoryLoading, setRecentHistoryLoading] = useState(false);

  const [playingSong, setPlayingSong] = useState(null);
  const [currentSong, setCurrentSong] = useState(null);
  const [search, setSearch] = useState("");
  const [exploreTrack, setExploreTrack] = useState("");
  const [exploreArtist, setExploreArtist] = useState("");
  const [trackResults, setTrackResults] = useState([]);
  const [selectedTrack, setSelectedTrack] = useState(null);
  const [trackSearchLoading, setTrackSearchLoading] = useState(false);
  const [trackSearchError, setTrackSearchError] = useState("");
  const [mobileMenu, setMobileMenu] = useState(false);
  const [loading, setLoading] = useState(false);
  const [similarLoading, setSimilarLoading] = useState(false);
  const [error, setError] = useState("");
  const [similarError, setSimilarError] = useState("");
  const [playerMessage, setPlayerMessage] = useState("");

  useEffect(() => {
    if (!playerMessage) return;

    const timeoutId = window.setTimeout(() => {
      setPlayerMessage("");
    }, 5000);

    return () => window.clearTimeout(timeoutId);
  }, [playerMessage]);

  const [authSession, setAuthSession] = useState(() => {
    try {
      return JSON.parse(sessionStorage.getItem("moodtunes_session") || "null");
    } catch {
      return null;
    }
  });
  useEffect(() => {
    const handleSessionUpdated = (event) => {
      if (event.detail) {
        setAuthSession(event.detail);
      }
    };

    const handleSessionExpired = () => {
      setAuthSession(null);
      setShowAuth(true);
      setLikedSongs([]);
      setTrackFeedback({});
      setSavedSongs([]);
      setPlaylists([]);
      setRecentlyPlayed([]);
      setStorageUserId(null);
      setSelectedPlaylistId(null);
      setCurrentSong(null);
      setPlayingSong(null);
    };

    window.addEventListener("moodtunes:session-updated", handleSessionUpdated);
    window.addEventListener("moodtunes:session-expired", handleSessionExpired);

    return () => {
      window.removeEventListener("moodtunes:session-updated", handleSessionUpdated);
      window.removeEventListener("moodtunes:session-expired", handleSessionExpired);
    };
  }, []);

  const [showAuth, setShowAuth] = useState(false);
  const [authMode, setAuthMode] = useState("login");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [showAuthPassword, setShowAuthPassword] = useState(false);
  const [authLoading, setAuthLoading] = useState(false);
  const [authError, setAuthError] = useState("");
  const [authMessage, setAuthMessage] = useState("");
  const [currentAccountPassword, setCurrentAccountPassword] = useState("");
  const [showCurrentPassword, setShowCurrentPassword] = useState(false);
  const [newAccountPassword, setNewAccountPassword] = useState("");
  const [showNewPassword, setShowNewPassword] = useState(false);
  const [confirmDeleteText, setConfirmDeleteText] = useState("");
  const [accountActionLoading, setAccountActionLoading] = useState(false);
  const [accountActionMessage, setAccountActionMessage] = useState("");
  const [accountActionError, setAccountActionError] = useState("");

  const activeUserId = authSession?.user?.id || null;

  // Playback belongs to the active account too. Tear down the previous account's
  // mini-player whenever the authenticated user changes or signs out.
  useEffect(() => {
    setCurrentSong(null);
    setPlayingSong(null);
    setPlayerMessage("");
  }, [activeUserId]);

  // Load each account's own collections. Legacy global keys are intentionally not
  // migrated because their owner cannot be identified safely.
  useEffect(() => {
    if (!activeUserId) {
      setStorageUserId(null);
      setLikedSongs([]);
      setTrackFeedback({});
      setSavedSongs([]);
      setPlaylists([]);
      setRecentlyPlayed([]);
      setRecentHistoryLoading(false);
      setSelectedPlaylistId(null);
      return;
    }

    setStorageUserId(null);
    setLikedSongs(readStorage(getUserStorageKey(activeUserId, "liked")));
    setSavedSongs(readStorage(getUserStorageKey(activeUserId, "library")));
    setPlaylists(readStorage(getUserStorageKey(activeUserId, "playlists")));
    setRecentlyPlayed(readStorage(getUserStorageKey(activeUserId, "recent")));
    setSelectedPlaylistId(null);
    setStorageUserId(activeUserId);
  }, [activeUserId]);

  // Load listening activity from Supabase for the active account. Keep any
  // account-scoped local entries that are not already represented in the cloud.
  useEffect(() => {
    if (!activeUserId || storageUserId !== activeUserId || !authSession?.access_token) return;

    let cancelled = false;
    setRecentHistoryLoading(true);

    async function loadCloudListeningHistory() {
      try {
        const remoteHistory = await getListeningHistory(authSession.access_token, 100);
        if (cancelled) return;

        const remoteSongs = remoteHistory.map((record) => ({
          track_id: String(record.track_id),
          track_name: record.track_name || "Recently played track",
          artists: record.artist_name || "Artist details unavailable",
          played_at: record.played_at,
          listened_seconds: record.listened_seconds,
        }));

        setRecentlyPlayed((previous) => {
          const merged = new Map();
          remoteSongs.forEach((song) => merged.set(String(song.track_id), song));
          previous.forEach((song) => {
            const id = String(song?.track_id || "");
            if (id && !merged.has(id)) merged.set(id, song);
          });
          return [...merged.values()].slice(0, 100);
        });
      } catch (err) {
        if (!cancelled) {
          console.warn("Could not load cloud listening history:", err);
        }
      } finally {
        if (!cancelled) setRecentHistoryLoading(false);
      }
    }

    loadCloudListeningHistory();
    return () => {
      cancelled = true;
    };
  }, [activeUserId, storageUserId, authSession?.access_token]);

  // Load cloud feedback for the active account. Legacy locally liked tracks are
  // migrated to positive feedback once, without overwriting existing dislikes.
  useEffect(() => {
    if (!activeUserId || storageUserId !== activeUserId || !authSession?.access_token) return;

    let cancelled = false;

    async function loadFeedback() {
      try {
        const remoteFeedback = await getTrackFeedback(authSession.access_token);
        if (cancelled) return;

        const feedbackMap = {};
        remoteFeedback.forEach((record) => {
          if (record?.track_id && (record.feedback === 1 || record.feedback === -1)) {
            feedbackMap[String(record.track_id)] = record.feedback;
          }
        });

        const localLiked = readStorage(getUserStorageKey(activeUserId, "liked"));
        for (const song of localLiked) {
          const trackId = String(song?.track_id || "");
          if (!trackId || Object.prototype.hasOwnProperty.call(feedbackMap, trackId)) continue;
          await submitTrackFeedback(trackId, 1, authSession.access_token);
          feedbackMap[trackId] = 1;
        }

        if (!cancelled) {
          setTrackFeedback(feedbackMap);
          setLikedSongs((previous) => {
            const likedIds = new Set(
              Object.entries(feedbackMap)
                .filter(([, value]) => value === 1)
                .map(([trackId]) => trackId)
            );
            const existing = new Map(previous.map((song) => [String(song.track_id), song]));
            return [...likedIds].map((trackId) => existing.get(trackId) || {
              track_id: trackId,
              track_name: "Liked track",
              artists: "Track details will appear when available",
            });
          });
        }
      } catch (err) {
        if (!cancelled) setFeedbackMessage(err.message || "Could not load your music feedback.");
      }
    }

    loadFeedback();
    return () => { cancelled = true; };
  }, [activeUserId, storageUserId, authSession?.access_token]);

  // Load the authenticated user's cloud library. Existing account-scoped
  // local collections are migrated only when the matching Supabase collection
  // is empty, preventing local data from overwriting an existing cloud library.
  useEffect(() => {
    if (!activeUserId || storageUserId !== activeUserId || !authSession?.access_token) return;

    let cancelled = false;

    async function loadCloudLibrary() {
      setLibraryLoading(true);
      setLibraryMessage("");

      const token = authSession.access_token;
      const cachedSaved = readStorage(getUserStorageKey(activeUserId, "library"));
      const cachedPlaylists = readStorage(getUserStorageKey(activeUserId, "playlists"));

      try {
        let remoteSaved = await getSavedTracks(token);
        const remoteSavedIds = new Set(remoteSaved.map((record) => record.track_id));

        // Migrate only missing saved IDs; never overwrite or remove cloud data.
        for (const song of cachedSaved) {
          if (song?.track_id && !remoteSavedIds.has(song.track_id)) {
            await saveTrack(song.track_id, token);
          }
        }
        remoteSaved = await getSavedTracks(token);

        let remotePlaylists = await getPlaylists(token);
        const remotePlaylistNames = new Set(
          remotePlaylists.map((playlist) => playlist.name)
        );

        // Migrate local playlists that do not already exist remotely. Existing
        // remote playlists are left intact; matching names are treated as the
        // same collection for this one-time local-to-cloud migration.
        for (const cachedPlaylist of cachedPlaylists) {
          let remotePlaylist = remotePlaylists.find(
            (playlist) => playlist.name === cachedPlaylist.name
          );

          if (!remotePlaylist && !remotePlaylistNames.has(cachedPlaylist.name)) {
            const created = await createPlaylistRequest(
              cachedPlaylist.name || "My Playlist",
              token
            );
            remotePlaylist = created?.data?.[0];
            if (remotePlaylist?.id) {
              remotePlaylists = [...remotePlaylists, remotePlaylist];
              remotePlaylistNames.add(remotePlaylist.name);
            }
          }

          if (!remotePlaylist?.id) continue;

          const existingTrackRows = await getPlaylistTracks(remotePlaylist.id, token);
          const existingTrackIds = new Set(
            existingTrackRows.map((record) => record.track_id)
          );

          for (let index = 0; index < (cachedPlaylist.songs || []).length; index += 1) {
            const song = cachedPlaylist.songs[index];
            if (song?.track_id && !existingTrackIds.has(song.track_id)) {
              await addTrackToPlaylist(
                remotePlaylist.id,
                song.track_id,
                token,
                index
              );
            }
          }
        }

        remotePlaylists = await getPlaylists(token);

        if (cancelled) return;

        const cachedSongById = new Map();
        [
          ...cachedSaved,
          ...cachedPlaylists.flatMap((playlist) => playlist.songs || []),
        ].forEach((song) => {
          if (song?.track_id) cachedSongById.set(song.track_id, song);
        });

        const hydratedSaved = remoteSaved.map((record) =>
          cachedSongById.get(record.track_id) || {
            track_id: record.track_id,
            track_name: "Saved track",
            artists: "Track details will appear when available",
          }
        );

        const hydratedPlaylists = await Promise.all(
          remotePlaylists.map(async (remotePlaylist) => {
            const trackRecords = await getPlaylistTracks(remotePlaylist.id, token);
            const cachedMatch = cachedPlaylists.find(
              (playlist) =>
                playlist.id === remotePlaylist.id ||
                playlist.name === remotePlaylist.name
            );

            const playlistSongs = trackRecords.map((record) =>
              cachedSongById.get(record.track_id) || {
                track_id: record.track_id,
                track_name: "Saved track",
                artists: "Track details will appear when available",
              }
            );

            return {
              id: remotePlaylist.id,
              name: remotePlaylist.name,
              songs: playlistSongs,
              coverIndex: cachedMatch?.coverIndex ?? 0,
              createdAt: remotePlaylist.created_at,
            };
          })
        );

        setSavedSongs(hydratedSaved);
        setPlaylists(hydratedPlaylists);
      } catch (err) {
        if (!cancelled) {
          setLibraryMessage(
            `Your cloud library could not be loaded: ${err.message || "Please try again."}`
          );
        }
      } finally {
        if (!cancelled) setLibraryLoading(false);
      }
    }

    loadCloudLibrary();
    return () => {
      cancelled = true;
    };
  }, [activeUserId, storageUserId, authSession?.access_token]);

  // Never write data until the collections for the currently signed-in account
  // have finished loading. This prevents one account's state overwriting another's.
  useEffect(() => {
    if (!activeUserId || storageUserId !== activeUserId) return;
    localStorage.setItem(
      getUserStorageKey(activeUserId, "liked"),
      JSON.stringify(likedSongs)
    );
  }, [activeUserId, storageUserId, likedSongs]);

  useEffect(() => {
    if (!activeUserId || storageUserId !== activeUserId) return;
    localStorage.setItem(
      getUserStorageKey(activeUserId, "library"),
      JSON.stringify(savedSongs)
    );
  }, [activeUserId, storageUserId, savedSongs]);

  useEffect(() => {
    if (!activeUserId || storageUserId !== activeUserId) return;
    localStorage.setItem(
      getUserStorageKey(activeUserId, "recent"),
      JSON.stringify(recentlyPlayed)
    );
  }, [activeUserId, storageUserId, recentlyPlayed]);

  useEffect(() => {
    if (!activeUserId || storageUserId !== activeUserId) return;
    localStorage.setItem(
      getUserStorageKey(activeUserId, "playlists"),
      JSON.stringify(playlists)
    );
  }, [activeUserId, storageUserId, playlists]);

  useEffect(() => {
    let cancelled = false;

    async function loadRecommendations() {
      setLoading(true);
      setError("");
      setSongs([]);
      try {
        const recommendations = await getMoodRecommendations(selectedMood, 10);
        if (!cancelled) setSongs(recommendations);
      } catch (err) {
        if (!cancelled) setError(err.message || "Could not load recommendations.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadRecommendations();
    return () => { cancelled = true; };
  }, [selectedMood]);

  const allVisibleSongs = [
    ...songs, ...madeForYouSongs, ...similarSongs, ...trackResults,
    ...likedSongs, ...savedSongs, ...recentlyPlayed,
  ];

  useEffect(() => {
    if (allVisibleSongs.length === 0) return;
    let cancelled = false;

    async function loadSpotifyArtwork() {
      const uniqueSongs = [...new Map(
        allVisibleSongs
          .filter((song) => song?.track_id && !songArtwork[song.track_id])
          .map((song) => [song.track_id, song])
      ).values()];

      const artwork = {};
      await Promise.all(uniqueSongs.map(async (song) => {
        const spotifyUrl = `https://open.spotify.com/track/${encodeURIComponent(song.track_id)}`;
        try {
          const response = await fetch(
            `https://open.spotify.com/oembed?url=${encodeURIComponent(spotifyUrl)}`
          );
          if (!response.ok) return;
          const data = await response.json();
          if (data.thumbnail_url) artwork[song.track_id] = data.thumbnail_url;
        } catch (err) {
          console.warn("Spotify artwork lookup failed:", song.track_name, err);
        }
      }));

      if (!cancelled && Object.keys(artwork).length > 0) {
        setSongArtwork((previous) => ({ ...previous, ...artwork }));
      }
    }

    loadSpotifyArtwork();
    return () => { cancelled = true; };
  }, [songs, madeForYouSongs, similarSongs, trackResults, likedSongs, savedSongs, recentlyPlayed]);

  const loadMadeForYou = async () => {
    if (!authSession?.access_token) {
      setMadeForYouError("Please log in to get recommendations made for you.");
      setMadeForYouSongs([]);
      return;
    }

    setMadeForYouLoading(true);
    setMadeForYouError("");
    try {
      const recommendations = await getMadeForYouRecommendations(10);
      setMadeForYouSongs(recommendations);
      if (!recommendations.length) {
        setMadeForYouError("We couldn't find new recommendations yet. Listen to some songs for at least 20 seconds, or interact with tracks to build your taste profile.");
      }
    } catch (err) {
      setMadeForYouError(err.message || "Could not load your recommendations.");
      setMadeForYouSongs([]);
    } finally {
      setMadeForYouLoading(false);
    }
  };

  const navigate = (destination) => {
    setPage(destination);
    if (destination !== "Your Library") setSelectedPlaylistId(null);
    setMobileMenu(false);
    setSearch("");

    // Clear old account feedback when navigating.
    setAccountActionMessage("");
    setAccountActionError("");
  };

  const toggleLike = async (song) => {
    if (!authSession?.access_token) {
      setFeedbackMessage("Please log in to save your music preferences.");
      return;
    }

    const trackId = String(song.track_id);
    const currentFeedback = trackFeedback[trackId];
    try {
      if (currentFeedback === 1) {
        await removeTrackFeedback(trackId, authSession.access_token);
        setTrackFeedback((previous) => {
          const next = { ...previous };
          delete next[trackId];
          return next;
        });
        setLikedSongs((previous) => previous.filter((item) => String(item.track_id) !== trackId));
      } else {
        await submitTrackFeedback(trackId, 1, authSession.access_token);
        setTrackFeedback((previous) => ({ ...previous, [trackId]: 1 }));
        setLikedSongs((previous) => [song, ...previous.filter((item) => String(item.track_id) !== trackId)]);
      }
      setFeedbackMessage("");
    } catch (err) {
      setFeedbackMessage(err.message || "Could not update your like.");
    }
  };

  const toggleDislike = async (song) => {
    if (!authSession?.access_token) {
      setFeedbackMessage("Please log in to save your music preferences.");
      return;
    }

    const trackId = String(song.track_id);
    const currentFeedback = trackFeedback[trackId];
    try {
      if (currentFeedback === -1) {
        await removeTrackFeedback(trackId, authSession.access_token);
        setTrackFeedback((previous) => {
          const next = { ...previous };
          delete next[trackId];
          return next;
        });
      } else {
        await submitTrackFeedback(trackId, -1, authSession.access_token);
        setTrackFeedback((previous) => ({ ...previous, [trackId]: -1 }));
        setLikedSongs((previous) => previous.filter((item) => String(item.track_id) !== trackId));
      }
      setFeedbackMessage("");
    } catch (err) {
      setFeedbackMessage(err.message || "Could not update your feedback.");
    }
  };

  const toggleSave = async (song) => {
    if (!authSession?.access_token) {
      setLibraryMessage("Please log in to save tracks to your library.");
      return;
    }

    const alreadySaved = savedSongs.some((item) => item.track_id === song.track_id);

    try {
      if (alreadySaved) {
        await removeSavedTrack(song.track_id, authSession.access_token);
        setSavedSongs((previous) =>
          previous.filter((item) => item.track_id !== song.track_id)
        );
      } else {
        await saveTrack(song.track_id, authSession.access_token);
        setSavedSongs((previous) => [song, ...previous]);
      }
      setLibraryMessage("");
    } catch (err) {
      setLibraryMessage(err.message || "Could not update saved tracks.");
    }
  };

  const createPlaylist = async (event) => {
    event.preventDefault();
    const name = newPlaylistName.trim();
    if (!name || !authSession?.access_token) return;

    try {
      const result = await createPlaylistRequest(name, authSession.access_token);
      const remotePlaylist = result?.data?.[0];
      if (!remotePlaylist?.id) throw new Error("Playlist creation returned no playlist ID.");

      const playlist = {
        id: remotePlaylist.id,
        name: remotePlaylist.name,
        songs: [],
        coverIndex: Math.floor(Math.random() * gradients.length),
        createdAt: remotePlaylist.created_at,
      };

      setPlaylists((previous) => [playlist, ...previous]);
      setNewPlaylistName("");
      setShowCreatePlaylist(false);
      setSelectedPlaylistId(playlist.id);
      setLibraryMessage("");
    } catch (err) {
      setLibraryMessage(err.message || "Could not create playlist.");
    }
  };

  const addToPlaylist = async (song, playlistId) => {
    if (!authSession?.access_token) return;

    const playlist = playlists.find((item) => item.id === playlistId);
    if (!playlist || playlist.songs.some((item) => item.track_id === song.track_id)) return;

    try {
      await addTrackToPlaylist(
        playlistId,
        song.track_id,
        authSession.access_token,
        playlist.songs.length
      );
      setPlaylists((previous) =>
        previous.map((item) =>
          item.id === playlistId
            ? { ...item, songs: [song, ...item.songs] }
            : item
        )
      );
      setLibraryMessage("");
    } catch (err) {
      setLibraryMessage(err.message || "Could not add track to playlist.");
    }
  };

  const removeFromPlaylist = async (song) => {
    if (!authSession?.access_token || !selectedPlaylistId) return;

    try {
      await removeTrackFromPlaylist(
        selectedPlaylistId,
        song.track_id,
        authSession.access_token
      );
      setPlaylists((previous) =>
        previous.map((playlist) =>
          playlist.id === selectedPlaylistId
            ? {
                ...playlist,
                songs: playlist.songs.filter((item) => item.track_id !== song.track_id),
              }
            : playlist
        )
      );
      setLibraryMessage("");
    } catch (err) {
      setLibraryMessage(err.message || "Could not remove track from playlist.");
    }
  };

  const deletePlaylist = async (playlistId) => {
    if (!authSession?.access_token) return;

    try {
      await deletePlaylistRequest(playlistId, authSession.access_token);
      setPlaylists((previous) => previous.filter((playlist) => playlist.id !== playlistId));
      setSelectedPlaylistId(null);
      setLibraryMessage("");
    } catch (err) {
      setLibraryMessage(err.message || "Could not delete playlist.");
    }
  };

  const renamePlaylist = async (playlistId) => {
    const name = playlistNameDraft.trim();
    if (!name || !authSession?.access_token) return;

    try {
      await renamePlaylistRequest(playlistId, name, authSession.access_token);
      setPlaylists((previous) =>
        previous.map((playlist) =>
          playlist.id === playlistId ? { ...playlist, name } : playlist
        )
      );
      setEditingPlaylist(false);
      setPlaylistNameDraft("");
      setLibraryMessage("");
    } catch (err) {
      setLibraryMessage(err.message || "Could not rename playlist.");
    }
  };

  const changePlaylistCover = (playlistId) => {
    setPlaylists((previous) =>
      previous.map((playlist) =>
        playlist.id === playlistId
          ? { ...playlist, coverIndex: ((playlist.coverIndex ?? 0) + 1) % gradients.length }
          : playlist
      )
    );
  };

  const movePlaylistSong = async (song, direction) => {
    const activePlaylist = playlists.find((playlist) => playlist.id === selectedPlaylistId);
    if (!activePlaylist || !authSession?.access_token) return;

    const currentIndex = activePlaylist.songs.findIndex(
      (item) => item.track_id === song.track_id
    );
    const nextIndex = currentIndex + direction;
    if (currentIndex < 0 || nextIndex < 0 || nextIndex >= activePlaylist.songs.length) return;

    const reordered = [...activePlaylist.songs];
    [reordered[currentIndex], reordered[nextIndex]] = [
      reordered[nextIndex],
      reordered[currentIndex],
    ];

    setPlaylists((previous) =>
      previous.map((playlist) =>
        playlist.id === selectedPlaylistId
          ? { ...playlist, songs: reordered }
          : playlist
      )
    );

    try {
      await reorderPlaylistTracks(
        selectedPlaylistId,
        reordered.map((item) => item.track_id),
        authSession.access_token
      );
      setLibraryMessage("");
    } catch (err) {
      setLibraryMessage(err.message || "Could not save the new playlist order.");
    }
  };

  const handlePlay = (song) => {
    setPlayerMessage("");

    const spotifyTrackId = String(song?.track_id || "").trim();
    if (!/^[A-Za-z0-9]{22}$/.test(spotifyTrackId)) {
      setPlayerMessage(
        `A valid Spotify track ID is not available for "${song?.track_name || "this track"}".`
      );
      return;
    }

    // Load the selected track in Spotify's official embedded player.
    // The listener starts playback using Spotify's own controls.
    setCurrentSong(song);
    setPlayingSong(spotifyTrackId);
  };

  const handleQualifiedListen = async ({ trackId, listenedMs }) => {
    const listenedSong = currentSong?.track_id === trackId
      ? currentSong
      : allVisibleSongs.find((song) => String(song.track_id) === String(trackId));

    if (!listenedSong) return;

    if (!authSession?.access_token) {
      setPlayerMessage("Log in to save your listening activity.");
      return;
    }

    const listenedSeconds = Math.max(20, Math.floor((listenedMs || 20000) / 1000));

    try {
      await saveListeningEvent(
        trackId,
        listenedSong.track_name || "Unknown track",
        listenedSong.artists || listenedSong.artist_name || "Unknown artist",
        listenedSeconds,
        authSession.access_token
      );

      const historyEntry = {
        ...listenedSong,
        played_at: new Date().toISOString(),
        listened_seconds: listenedSeconds,
      };

      setRecentlyPlayed((previous) => [
        historyEntry,
        ...previous.filter((item) => String(item.track_id) !== String(trackId)),
      ]);
      setPlayerMessage("Listening activity recorded after 20 seconds of playback.");
    } catch (err) {
      setPlayerMessage(
        `Playback reached 20 seconds, but listening activity could not be saved: ${err.message || "Please try again."}`
      );
    }
  };

  const searchTracks = async (event) => {
    event.preventDefault();
    const query = exploreTrack.trim();
    if (!query) return;

    setTrackSearchLoading(true);
    setTrackSearchError("");
    setTrackResults([]);
    setSelectedTrack(null);
    setSimilarSongs([]);

    try {
      const response = await fetch(
        `${API_BASE_URL}/tracks/search?q=${encodeURIComponent(query)}`
      );
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Song search failed.");
      setTrackResults(data.results || []);
      if (!data.results?.length) {
        setTrackSearchError("No matching tracks found. Try another spelling or search term.");
      }
    } catch (err) {
      setTrackSearchError(err.message || "Could not search tracks.");
    } finally {
      setTrackSearchLoading(false);
    }
  };

  const findSimilarSongs = async (event) => {
    event.preventDefault();
    const trackName = selectedTrack?.track_name || exploreTrack.trim();
    const artistName = selectedTrack?.artists || exploreArtist.trim();

    if (!trackName || !artistName) {
      setSimilarError("Search for a song and select the exact track first.");
      return;
    }

    setSimilarLoading(true);
    setSimilarError("");
    setSimilarSongs([]);

    try {
      const params = new URLSearchParams({
        track_name: trackName,
        artist_name: artistName,
        top_n: "10",
      });
      const response = await fetch(`${API_BASE_URL}/recommendations/similar?${params}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not find similar songs.");
      setSimilarSongs(data.recommendations || []);
      if (!data.recommendations?.length) setSimilarError("No similar tracks were found.");
    } catch (err) {
      setSimilarError(err.message || "Could not find similar songs.");
    } finally {
      setSimilarLoading(false);
    }
  };

  const handleAuthSubmit = async (event) => {
    event.preventDefault();
    setAuthError("");
    setAuthMessage("");

    const email = authEmail.trim().toLowerCase();
    if (!email || !authPassword) {
      setAuthError("Enter your email address and password.");
      return;
    }

    setAuthLoading(true);
    try {
      if (authMode === "signup") {
        await signUp(email, authPassword);

        // Always require an explicit login after registration.
        // Do not persist or use any session returned by Supabase signup.
        sessionStorage.removeItem("moodtunes_session");
        setAuthSession(null);
        setAuthMode("login");
        setAuthPassword("");
        setAuthMessage(
          "Your account has been created successfully. Please log in to continue."
        );
      } else {
        const result = await signIn(email, authPassword);
        if (!result?.access_token || !result?.user?.id) {
          throw new Error("Login did not return a valid user session. Please try again.");
        }
        const nextSession = {
          access_token: result.access_token,
          refresh_token: result.refresh_token || null,
          user: result.user,
        };
        sessionStorage.setItem("moodtunes_session", JSON.stringify(nextSession));
        setAuthSession(nextSession);
        setAuthPassword("");
      }
    } catch (err) {
      setAuthError(getReadableAuthError(err, authMode));
    } finally {
      setAuthLoading(false);
    }
  };

  const handleLogout = () => {
    // Stop and unmount the previous account's Spotify embed immediately.
    setCurrentSong(null);
    setPlayingSong(null);
    setPlayerMessage("");
    sessionStorage.removeItem("moodtunes_session");
    setAuthSession(null);
    setShowAuth(false);
    setAuthPassword("");
    setLikedSongs([]);
    setTrackFeedback({});
    setSavedSongs([]);
    setPlaylists([]);
    setRecentlyPlayed([]);
    setStorageUserId(null);
    setPage("Discover");
    setSelectedPlaylistId(null);
  };

  const handleUpdatePassword = async (event) => {
    event.preventDefault();
    setAccountActionError("");
    setAccountActionMessage("");
    if (!currentAccountPassword) {
      setAccountActionError("Enter your current password to continue.");
      return;
    }
    if (newAccountPassword.length < 8) {
      setAccountActionError("Your new password must contain at least 8 characters.");
      return;
    }
    setAccountActionLoading(true);
    try {
      const result = await updateAccountPassword(
        currentAccountPassword,
        newAccountPassword,
        authSession.access_token
      );
      setAccountActionMessage(result.message || "Password updated successfully.");
      setCurrentAccountPassword("");
      setNewAccountPassword("");
      setShowCurrentPassword(false);
      setShowNewPassword(false);
    } catch (err) {
      setAccountActionError(err.message || "Could not update your password.");
    } finally {
      setAccountActionLoading(false);
    }
  };

  const handleDeleteAccount = async () => {
    setAccountActionError("");
    setAccountActionMessage("");
    if (confirmDeleteText !== "DELETE") {
      setAccountActionError('Type DELETE exactly to confirm account deletion.');
      return;
    }
    if (!window.confirm("This permanently deletes your MoodTunes account. This action cannot be undone. Continue?")) return;
    setAccountActionLoading(true);
    try {
      await deleteAccount(authSession.access_token);
      setCurrentSong(null);
      setPlayingSong(null);
      setPlayerMessage("");
      sessionStorage.removeItem("moodtunes_session");
      setAuthSession(null);
      setShowAuth(true);
      setAuthPassword("");
      setConfirmDeleteText("");
      setAuthMessage("Your MoodTunes account has been deleted.");
    } catch (err) {
      setAccountActionError(err.message || "Could not delete your account.");
    } finally {
      setAccountActionLoading(false);
    }
  };

  const filteredSongs = songs.filter((song) =>
    `${song.track_name} ${song.artists}`.toLowerCase().includes(search.toLowerCase())
  );

  useEffect(() => {
    if (page === "Made for You" && authSession?.access_token) {
      loadMadeForYou();
    }
  }, [page, authSession?.access_token]);

  if (!authSession?.access_token) {
    if (!showAuth) {
      return (
        <LandingScreen
          onGetStarted={() => {
            setAuthMode("signup");
            setAuthError("");
            setAuthMessage("");
            setShowAuth(true);
          }}
          onLogin={() => {
            setAuthMode("login");
            setAuthError("");
            setAuthMessage("");
            setShowAuth(true);
          }}
        />
      );
    }

    return (
      <AuthScreen
        mode={authMode}
        setMode={(mode) => {
          setAuthMode(mode);
          setAuthError("");
          setAuthMessage("");
          setAuthPassword("");
        }}
        email={authEmail}
        setEmail={setAuthEmail}
        password={authPassword}
        setPassword={setAuthPassword}
        showPassword={showAuthPassword}
        setShowPassword={setShowAuthPassword}
        loading={authLoading}
        error={authError}
        message={authMessage}
        onSubmit={handleAuthSubmit}
        onBack={() => {
          setShowAuth(false);
          setAuthError("");
          setAuthMessage("");
          setAuthPassword("");
        }}
      />
    );
  }

  if (activeUserId && storageUserId !== activeUserId) {
    return (
      <div className="min-h-screen bg-[#09080d] text-white flex items-center justify-center">
        <div className="text-center">
          <div className="mx-auto mb-4 h-10 w-10 animate-spin rounded-full border-2 border-pink-500/25 border-t-pink-500" />
          <p className="text-sm text-gray-400">Loading your personal music space...</p>
        </div>
      </div>
    );
  }

  const accountEmail = authSession.user?.email || authEmail || "MoodTunes user";
  const accountInitial = accountEmail.charAt(0).toUpperCase();

  return (
    <div className="min-h-screen bg-[#09090d] text-white">
      <div className="flex min-h-screen">
        {mobileMenu && (
          <div className="fixed inset-0 z-40 bg-black/70 md:hidden" onClick={() => setMobileMenu(false)} />
        )}

        <aside className={`fixed inset-y-0 left-0 z-50 flex w-64 flex-col border-r border-white/[0.06] bg-[#0d0d13] px-6 py-7 transition-transform duration-300 md:sticky md:top-0 md:h-screen md:translate-x-0 ${mobileMenu ? "translate-x-0" : "-translate-x-full"}`}>
          <div className="mb-12 flex items-center justify-between">
            <button onClick={() => navigate("Discover")} className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-pink-500 shadow-lg shadow-pink-500/20">
                <Headphones size={22} />
              </div>
              <span className="text-xl font-bold tracking-tight">Mood<span className="text-pink-400">Tunes</span></span>
            </button>
            <button onClick={() => setMobileMenu(false)} className="md:hidden"><X size={21} /></button>
          </div>

          <p className="mb-4 text-[10px] font-bold uppercase tracking-[0.2em] text-gray-500">Menu</p>
          <nav className="space-y-2">
            {navItems.map(({ label, icon: Icon }) => (
              <button key={label} onClick={() => navigate(label)} className={`flex w-full items-center gap-3 rounded-xl px-4 py-3 text-sm transition ${page === label ? "bg-pink-500/10 font-semibold text-pink-400" : "text-gray-400 hover:bg-white/[0.04] hover:text-white"}`}>
                <Icon size={19} />{label}
              </button>
            ))}
          </nav>

          <div className="my-8 border-t border-white/[0.06]" />
          <p className="mb-4 text-[10px] font-bold uppercase tracking-[0.2em] text-gray-500">Your space</p>
          <nav className="space-y-2">
            {spaceItems.map(({ label, icon: Icon }) => (
              <button key={label} onClick={() => navigate(label)} className={`flex w-full items-center gap-3 rounded-xl px-4 py-3 text-sm transition ${page === label ? "bg-pink-500/10 font-semibold text-pink-400" : "text-gray-400 hover:bg-white/[0.04] hover:text-white"}`}>
                <Icon size={19} />{label}
              </button>
            ))}
          </nav>

          <div className="mt-auto rounded-2xl border border-pink-500/15 bg-gradient-to-br from-pink-500/10 to-purple-500/5 p-4">
            <Sparkles className="mb-3 text-pink-400" size={20} />
            <p className="text-sm font-semibold">Music that gets you.</p>
            <p className="mt-1 text-xs leading-5 text-gray-400">Discover songs that match your musical preferences.</p>
          </div>
        </aside>

        <main className={`min-w-0 flex-1 px-5 py-6 pb-28 md:px-10 md:py-8 md:pb-32 lg:px-14 ${currentSong ? "pb-36" : ""}`}>
          <header className="mb-12 flex items-center justify-between gap-4">
            <div className="flex min-w-0 items-center gap-3">
              <button onClick={() => setMobileMenu(true)} className="rounded-lg border border-white/10 p-2 md:hidden"><Menu size={20} /></button>
              {page === "Discover" ? (
                <div className="relative hidden w-72 sm:block lg:w-96">
                  <Search size={18} className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-500" />
                  <input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search recommendations..." className="w-full rounded-full border border-white/[0.07] bg-[#14141b] py-3 pl-11 pr-4 text-sm outline-none placeholder:text-gray-600 focus:border-pink-500/50" />
                </div>
              ) : (
                <div><p className="text-xs text-gray-500">MOODTUNES</p><h1 className="text-xl font-bold">{page}</h1></div>
              )}
            </div>
            <div className="flex items-center gap-4">
              <button onClick={() => navigate("Settings")} className="flex h-10 w-10 items-center justify-center rounded-full border border-pink-400/30 bg-gradient-to-br from-pink-500 to-purple-700 text-sm font-bold">{accountInitial}</button>
            </div>
          </header>

          {page === "Discover" && (
            <div className="relative mb-8 w-full sm:hidden">
              <Search size={18} className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-500" />
              <input
                value={search}
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Search recommendations..."
                aria-label="Search recommendations"
                className="w-full rounded-full border border-white/[0.07] bg-[#14141b] py-3 pl-11 pr-4 text-sm outline-none placeholder:text-gray-600 focus:border-pink-500/50"
              />
            </div>
          )}

          {feedbackMessage && page !== "Made for You" && (
            <div role="status" className="mb-5 rounded-xl border border-amber-500/20 bg-amber-500/5 px-4 py-3 text-sm text-amber-200">
              {feedbackMessage}
            </div>
          )}

          {playerMessage && (
            <div className="mb-6 flex items-center justify-between rounded-xl border border-amber-500/20 bg-amber-500/5 px-4 py-3 text-sm text-amber-200">
              <span>{playerMessage}</span>
              <button onClick={() => setPlayerMessage("")} aria-label="Dismiss"><X size={16} /></button>
            </div>
          )}

          {page === "Discover" && (
            <>
              <section className="mb-12">
                <p className="mb-3 text-sm font-medium text-pink-400">YOUR MUSIC, YOUR MOMENT</p>
                <h1 className="max-w-2xl text-4xl font-bold leading-tight tracking-tight sm:text-5xl lg:text-6xl">
                  Find the music that<br />
                  <span className="bg-gradient-to-r from-pink-400 to-purple-400 bg-clip-text text-transparent">feels like you.</span>
                </h1>
                <p className="mt-5 max-w-xl text-sm leading-7 text-gray-400 sm:text-base">
                  Explore music through moods, discover similar tracks, and get personalised recommendations shaped by your listening history and music preferences.
                </p>
              </section>

              <section className="mb-14">
                <div className="mb-6"><p className="mb-2 text-xs font-semibold uppercase tracking-[0.18em] text-gray-500">Start with a feeling</p><h2 className="text-2xl font-bold">What's your mood today?</h2></div>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                  {moods.map((mood) => {
                    const MoodIcon = mood.icon;
                    return (
                      <motion.button key={mood.name} whileHover={{ y: -4 }} onClick={() => setSelectedMood(mood.name)} className={`rounded-2xl border bg-gradient-to-br p-4 text-left transition ${mood.color} ${selectedMood === mood.name ? "border-pink-400/70 ring-1 ring-pink-400/30" : "border-white/[0.07] hover:border-white/20"}`}>
                        <MoodIcon size={30} /><h3 className="mt-5 font-semibold">{mood.name}</h3>
                        <p className="mt-1 text-xs text-gray-400">{mood.description}</p>
                        {selectedMood === mood.name && <span className="mt-3 inline-block text-[10px] font-bold uppercase tracking-wider text-pink-400">Selected</span>}
                      </motion.button>
                    );
                  })}
                </div>
              </section>

              <section className="mb-14">
                <div className="mb-6 flex items-end justify-between"><div><p className="mb-2 text-xs font-semibold uppercase tracking-[0.18em] text-pink-400"><Sparkles size={13} className="mr-1 inline" />Made for your mood</p><h2 className="text-2xl font-bold">{selectedMood} recommendations</h2></div><span className="text-xs text-gray-500">{songs.length} tracks</span></div>
                {loading && <LoadingMessage text="Finding music for your mood..." />}
                {error && <ErrorMessage message={error} />}
                {!loading && !error && <SongGrid songs={filteredSongs} artwork={songArtwork} likedSongs={likedSongs} savedSongs={savedSongs} playlists={playlists} onAddToPlaylist={addToPlaylist} playingSong={playingSong} onLike={toggleLike} onDislike={toggleDislike} feedback={trackFeedback} onSave={toggleSave} onPlay={handlePlay} />}
              </section>

              <section className="mb-10 rounded-3xl border border-pink-500/15 bg-gradient-to-r from-pink-500/[0.09] via-purple-500/[0.06] to-transparent p-6 sm:p-8">
                <div className="flex flex-col justify-between gap-6 sm:flex-row sm:items-center">
                  <div className="max-w-2xl">
                    <div className="mb-3 flex items-center gap-2 text-pink-400"><Sparkles size={18} /><span className="text-xs font-bold uppercase tracking-[0.16em]">Behind the music</span></div>
                    <h2 className="text-2xl font-bold">Curious about the science behind your recommendations?</h2>
                    <p className="mt-3 text-sm leading-6 text-gray-400">Discover how audio features, recommendation algorithms, listening history and your music preferences work together to make music discovery more personal.</p>
                  </div>
                  <button onClick={() => navigate("How It Works")} className="shrink-0 flex items-center justify-center gap-2 rounded-full bg-pink-500 px-6 py-3 text-sm font-semibold transition hover:bg-pink-400">How it works <ChevronRight size={17} /></button>
                </div>
              </section>
            </>
          )}

          {page === "How It Works" && (
            <section className="space-y-10">
              <div className="max-w-3xl">
                <button onClick={() => navigate("Discover")} className="mb-6 inline-flex items-center gap-2 text-sm text-gray-400 transition hover:text-white">
                  <ArrowLeft size={17} /> Back to Discover
                </button>
                <p className="mb-3 text-xs font-bold uppercase tracking-[0.18em] text-pink-400">THE TECHNOLOGY BEHIND MOODTUNES</p>
                <h1 className="text-3xl font-bold leading-tight sm:text-5xl">A little music. A little machine learning.</h1>
                <p className="mt-5 text-sm leading-7 text-gray-400 sm:text-base">
                  MoodTunes analyses the audio characteristics of songs and compares them to find tracks with a similar sound. Here's a look at the ideas powering the recommendations.
                </p>
              </div>

              <div className="grid gap-4 md:grid-cols-3">
                {[
                  { number: "01", title: "A catalogue of music", text: "The project uses a catalogue of Spotify tracks with audio characteristics such as energy, danceability, valence and tempo." },
                  { number: "02", title: "Turn sound into data", text: "Numerical audio features are cleaned and standardised so that features with different scales can be compared fairly." },
                  { number: "03", title: "Compare and recommend", text: "Distance and similarity calculations help rank tracks that fit a selected mood or resemble a song you already enjoy." },
                ].map((item) => (
                  <div key={item.number} className="rounded-2xl border border-white/[0.07] bg-[#121219] p-5">
                    <span className="text-xs font-bold tracking-widest text-pink-400">{item.number}</span>
                    <h2 className="mt-4 text-lg font-semibold">{item.title}</h2>
                    <p className="mt-2 text-sm leading-6 text-gray-400">{item.text}</p>
                  </div>
                ))}
              </div>

              <div className="grid gap-5 lg:grid-cols-2">
                <article className="rounded-2xl border border-white/[0.07] bg-[#121219] p-6">
                  <div className="mb-4 flex items-center gap-3">
                    <div className="rounded-xl bg-amber-400/10 p-3 text-amber-300"><SlidersHorizontal size={22} /></div>
                    <div><p className="text-xs font-semibold uppercase tracking-wider text-gray-500">Path 1</p><h2 className="text-xl font-bold">Mood-based recommendations</h2></div>
                  </div>
                  <p className="text-sm leading-6 text-gray-400">Choose Happy, Calm, Sad, Energetic or Focus. MoodTunes compares each track with a hand-designed audio profile for that selection.</p>
                  <div className="mt-5 rounded-xl border border-white/[0.06] bg-black/20 p-4">
                    <p className="text-sm font-semibold text-white">Weighted Euclidean distance</p>
                    <p className="mt-2 text-sm leading-6 text-gray-400">The recommender compares five features — energy, valence, danceability, acousticness and tempo. Feature weights determine how much each one contributes. Tracks with a smaller weighted distance are ranked closer to the selected profile.</p>
                  </div>
                </article>

                <article className="rounded-2xl border border-white/[0.07] bg-[#121219] p-6">
                  <div className="mb-4 flex items-center gap-3">
                    <div className="rounded-xl bg-sky-400/10 p-3 text-sky-300"><Compass size={22} /></div>
                    <div><p className="text-xs font-semibold uppercase tracking-wider text-gray-500">Path 2</p><h2 className="text-xl font-bold">Similar-song discovery</h2></div>
                  </div>
                  <p className="text-sm leading-6 text-gray-400">Search for a track in the catalogue and select the exact result. MoodTunes then finds tracks whose audio profiles are most alike.</p>
                  <div className="mt-5 rounded-xl border border-white/[0.06] bg-black/20 p-4">
                    <p className="text-sm font-semibold text-white">Cosine similarity</p>
                    <p className="mt-2 text-sm leading-6 text-gray-400">The system compares standardised values across nine audio features. Cosine similarity measures how closely the feature vectors point in the same direction; higher similarity means a closer audio-feature match.</p>
                  </div>
                </article>
              </div>

              <article className="rounded-2xl border border-pink-500/15 bg-gradient-to-br from-pink-500/[0.08] via-purple-500/[0.05] to-transparent p-6 sm:p-7">
                <div className="flex items-center gap-3">
                  <div className="rounded-xl bg-pink-500/10 p-3 text-pink-300"><Heart size={22} /></div>
                  <div><p className="text-xs font-semibold uppercase tracking-wider text-pink-300">Personalisation</p><h2 className="text-xl font-bold">Your listening and feedback shape the list</h2></div>
                </div>
                <p className="mt-4 max-w-4xl text-sm leading-7 text-gray-300">
                  MoodTunes uses both explicit and implicit feedback to personalise music discovery. Likes and dislikes are explicit signals that help estimate your music preferences. Qualified listening activity is recorded when you listen to a track for at least 20 seconds. Made for You combines these listening signals with your saved tracks and playlist additions to build a weighted audio-feature preference profile. Each distinct qualifying listened track contributes once, while explicit likes and dislikes take priority over implicit signals. The system uses cosine similarity to rank tracks against your overall music taste. Mood-based recommendations use a separate mood-matching approach, with additional personalisation based on explicit feedback after the minimum feedback threshold is reached.
                </p>
              </article>

              <div className="grid gap-5 md:grid-cols-2">
                <article className="rounded-2xl border border-white/[0.07] bg-[#121219] p-6">
                  <div className="mb-3 flex items-center gap-2 text-pink-400"><Sparkles size={19} /><h2 className="font-semibold text-white">Why was this song recommended?</h2></div>
                  <p className="text-sm leading-6 text-gray-400">MoodTunes can explain a recommendation by showing how selected audio features — such as energy, danceability, valence, acousticness and tempo — compare with the chosen track or mood profile.</p>
                </article>
                <article className="rounded-2xl border border-white/[0.07] bg-[#121219] p-6">
                  <div className="mb-3 flex items-center gap-2 text-purple-300"><Music2 size={19} /><h2 className="font-semibold text-white">What MoodTunes does not do</h2></div>
                  <p className="text-sm leading-6 text-gray-400">It does not detect your real emotions. You choose a mood, and the system matches that choice to audio-feature profiles. Mood profiles and their weights are currently heuristic choices, not learned from emotion labels.</p>
                </article>
              </div>

              <div className="flex flex-col items-start justify-between gap-4 rounded-2xl border border-white/[0.07] bg-[#121219] p-6 sm:flex-row sm:items-center">
                <div><h2 className="text-lg font-bold">Ready to explore the recommendations?</h2><p className="mt-1 text-sm text-gray-400">Try a mood or find songs similar to a track you love.</p></div>
                <div className="flex flex-wrap gap-3">
                  <button onClick={() => navigate("Discover")} className="rounded-full bg-pink-500 px-5 py-3 text-sm font-semibold transition hover:bg-pink-400">Explore moods</button>
                  <button onClick={() => navigate("Explore")} className="rounded-full border border-white/10 px-5 py-3 text-sm font-semibold text-gray-200 transition hover:bg-white/[0.05]">Find similar songs</button>
                </div>
              </div>
            </section>
          )}

          {page === "Made for You" && (
            <section>
              <div className="mb-8 flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
                <PageIntro
                  eyebrow="YOUR PERSONAL SOUNDTRACK"
                  title="Made for You"
                  description="Recommendations shaped by your listening history, likes, dislikes, saved tracks, and playlists."
                />
                <button
                  onClick={loadMadeForYou}
                  disabled={madeForYouLoading}
                  className="mb-8 inline-flex shrink-0 items-center justify-center gap-2 rounded-full border border-pink-500/30 px-5 py-3 text-sm font-semibold text-pink-300 transition hover:bg-pink-500/10 disabled:cursor-wait disabled:opacity-50"
                >
                  <Sparkles size={16} />
                  {madeForYouLoading ? "Refreshing..." : "Refresh recommendations"}
                </button>
              </div>

              {feedbackMessage && (
                <div role="status" className="mb-5 rounded-xl border border-amber-500/20 bg-amber-500/5 px-4 py-3 text-sm text-amber-200">
                  {feedbackMessage}
                </div>
              )}
              {madeForYouLoading && <LoadingMessage text="Learning your music taste..." />}
              {madeForYouError && !madeForYouLoading && <ErrorMessage message={madeForYouError} />}
              {!madeForYouLoading && !madeForYouError && (
                <>
                  <div className="mb-5 flex items-center justify-between">
                    <p className="text-sm text-gray-400">Your taste-based recommendations</p>
                    <span className="text-xs text-gray-500">{madeForYouSongs.length} tracks</span>
                  </div>
                  <SongGrid
                    songs={madeForYouSongs}
                    artwork={songArtwork}
                    likedSongs={likedSongs}
                    savedSongs={savedSongs}
                    playlists={playlists}
                    onAddToPlaylist={addToPlaylist}
                    playingSong={playingSong}
                    onLike={toggleLike}
                    onDislike={toggleDislike}
                    feedback={trackFeedback}
                    onSave={toggleSave}
                    onPlay={handlePlay}
                    emptyTitle="Your recommendations are waiting"
                    emptyText="Listen to songs for at least 20 seconds, like or dislike tracks, save favourites, or add songs to playlists to build your taste profile."
                  />
                </>
              )}
            </section>
          )}

          {page === "Explore" && (
            <section className="space-y-10">
              <div>
                <p className="mb-3 text-xs font-bold uppercase tracking-[0.18em] text-pink-400">DISCOVER YOUR NEXT FAVOURITE</p>
                <h1 className="mb-3 text-3xl font-bold sm:text-4xl">Find songs like the ones you love.</h1>
                <p className="mb-7 max-w-2xl text-sm leading-6 text-gray-400">Search for an exact track in the MoodTunes catalogue, select it, and discover music with similar audio features.</p>

                <form onSubmit={searchTracks} className="max-w-3xl">
                  <div className="flex flex-col gap-3 sm:flex-row">
                    <div className="relative flex-1">
                      <Search size={19} className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-400" />
                      <input required value={exploreTrack} onChange={(event) => { setExploreTrack(event.target.value); setSelectedTrack(null); }} placeholder="Search song title..." className="w-full rounded-full border border-white/10 bg-[#17171e] py-4 pl-12 pr-5 text-sm outline-none focus:border-pink-500/60" />
                    </div>
                    <button type="submit" disabled={trackSearchLoading} className="rounded-full bg-pink-500 px-7 py-4 text-sm font-semibold hover:bg-pink-400 disabled:opacity-50">{trackSearchLoading ? "Searching..." : "Search tracks"}</button>
                  </div>
                </form>
              </div>

              {trackSearchError && <ErrorMessage message={trackSearchError} />}

              {trackResults.length > 0 && (
                <section>
                  <div className="mb-4 flex items-center justify-between"><h2 className="text-xl font-bold">Search results</h2><span className="text-xs text-gray-500">{trackResults.length} matches</span></div>
                  <div className="space-y-2">
                    {trackResults.map((track) => {
                      const selected = selectedTrack?.track_id === track.track_id;
                      return (
                        <div key={track.track_id} className={`flex w-full items-center gap-3 rounded-xl border p-3 transition ${selected ? "border-pink-400/60 bg-pink-500/10" : "border-white/[0.07] bg-[#121219] hover:border-white/20"}`}>
                          <button
                            type="button"
                            onClick={() => { setSelectedTrack(track); setExploreArtist(track.artists || ""); setSimilarSongs([]); setSimilarError(""); }}
                            className="flex min-w-0 flex-1 items-center gap-4 text-left"
                            aria-label={`Select ${track.track_name} by ${track.artists}`}
                          >
                            <div className={`h-14 w-14 shrink-0 overflow-hidden rounded-lg bg-gradient-to-br ${gradients[track.track_id.length % gradients.length]}`}>
                              {songArtwork[track.track_id] ? <img src={songArtwork[track.track_id]} alt="" className="h-full w-full object-cover" /> : <div className="flex h-full items-center justify-center"><Music2 className="text-white/60" /></div>}
                            </div>
                            <div className="min-w-0 flex-1"><p className="truncate text-sm font-semibold">{track.track_name}</p><p className="mt-1 truncate text-xs text-gray-400">{track.artists}</p><p className="mt-1 truncate text-[11px] text-gray-500">{track.album_name || (Array.isArray(track.genres) ? track.genres.join(", ") : track.genres || "Track")}</p></div>
                            {selected && <span className="shrink-0 text-xs font-semibold text-pink-400">Selected</span>}
                          </button>
                          <button
                            type="button"
                            onClick={() => handlePlay(track)}
                            className="inline-flex shrink-0 items-center gap-2 rounded-full bg-pink-500 px-4 py-2.5 text-xs font-semibold text-white transition hover:bg-pink-400"
                            aria-label={`Play ${track.track_name}`}
                            title="Open this track in the Spotify player"
                          >
                            <Play size={14} fill="currentColor" />
                            <span className="hidden sm:inline">Play</span>
                          </button>
                        </div>
                      );
                    })}
                  </div>
                </section>
              )}

              {selectedTrack && (
                <div className="flex flex-col justify-between gap-4 rounded-2xl border border-pink-500/20 bg-pink-500/[0.06] p-5 sm:flex-row sm:items-center">
                  <div><p className="text-xs font-semibold uppercase tracking-wider text-pink-400">Selected track</p><h3 className="mt-1 font-semibold">{selectedTrack.track_name}</h3><p className="mt-1 text-sm text-gray-400">{selectedTrack.artists}</p></div>
                  <div className="flex flex-wrap gap-2">
                    <button onClick={() => handlePlay(selectedTrack)} className="inline-flex items-center justify-center gap-2 rounded-full border border-pink-400/40 px-5 py-3 text-sm font-semibold text-pink-200 transition hover:bg-pink-500/10">
                      <Play size={15} fill="currentColor" /> Play track
                    </button>
                    <button onClick={findSimilarSongs} disabled={similarLoading} className="rounded-full bg-pink-500 px-6 py-3 text-sm font-semibold hover:bg-pink-400 disabled:opacity-50">{similarLoading ? "Finding similar..." : "Find similar songs"}</button>
                  </div>
                </div>
              )}

              {similarError && <ErrorMessage message={similarError} />}
              {similarLoading && <LoadingMessage text="Finding songs with similar audio features..." />}
              {similarSongs.length > 0 && <section><h2 className="mb-5 text-2xl font-bold">Similar tracks</h2><SongGrid songs={similarSongs} artwork={songArtwork} likedSongs={likedSongs} savedSongs={savedSongs} playlists={playlists} onAddToPlaylist={addToPlaylist} playingSong={playingSong} onLike={toggleLike} onDislike={toggleDislike} feedback={trackFeedback} onSave={toggleSave} onPlay={handlePlay} /></section>}

              <section>
                <h2 className="mb-5 text-2xl font-bold">Browse by mood</h2>
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
                  {moods.map(({ name, color, icon: Icon }) => (
                    <button key={name} onClick={() => { setSelectedMood(name); navigate("Discover"); }} className={`relative h-36 overflow-hidden rounded-xl bg-gradient-to-br ${color} p-5 text-left transition hover:scale-[1.02]`}><Icon size={34} className="absolute right-4 top-4 text-white/50" /><span className="absolute bottom-5 left-5 text-xl font-bold">{name}</span></button>
                  ))}
                </div>
              </section>
            </section>
          )}

          {page === "Your Library" && (
            <section>
              {libraryLoading && <LoadingMessage text="Syncing your library..." />}
              {libraryMessage && <div className="mb-5"><ErrorMessage message={libraryMessage} /></div>}
              {selectedPlaylistId ? (
                (() => {
                  if (selectedPlaylistId === "__saved__") {
                    return (
                      <>
                        <button onClick={() => setSelectedPlaylistId(null)} className="mb-6 inline-flex items-center gap-2 text-sm text-gray-400 transition hover:text-white">
                          <ArrowLeft size={17} /> Back to your library
                        </button>
                        <PageIntro eyebrow="YOUR SAVED MUSIC" title="Saved Tracks" description={`${savedSongs.length} saved tracks`} />
                        <SongGrid
                          songs={savedSongs}
                          artwork={songArtwork}
                          likedSongs={likedSongs}
                          savedSongs={savedSongs}
                          playlists={playlists}
                          onAddToPlaylist={addToPlaylist}
                          onLike={toggleLike}
                          onDislike={toggleDislike}
                          feedback={trackFeedback}
                          onSave={toggleSave}
                          onPlay={handlePlay}
                          emptyTitle="No saved tracks yet"
                          emptyText="Use the Save menu on a song to add it to your library."
                        />
                      </>
                    );
                  }

                  if (selectedPlaylistId === "__liked__") {
                    return (
                      <>
                        <button onClick={() => setSelectedPlaylistId(null)} className="mb-6 inline-flex items-center gap-2 text-sm text-gray-400 transition hover:text-white">
                          <ArrowLeft size={17} /> Back to your library
                        </button>
                        <PageIntro eyebrow="YOUR FAVOURITES" title="Liked Songs" description={`${likedSongs.length} liked tracks`} />
                        <SongGrid
                          songs={likedSongs}
                          artwork={songArtwork}
                          likedSongs={likedSongs}
                          savedSongs={savedSongs}
                          playlists={playlists}
                          onAddToPlaylist={addToPlaylist}
                          onLike={toggleLike}
                          onDislike={toggleDislike}
                          feedback={trackFeedback}
                          onSave={toggleSave}
                          onPlay={handlePlay}
                          emptyTitle="No liked songs yet"
                          emptyText="Tap the heart on any track to add it to this collection."
                        />
                      </>
                    );
                  }

                  const activePlaylist = playlists.find((playlist) => playlist.id === selectedPlaylistId);
                  if (!activePlaylist) {
                    return (
                      <div className="py-10">
                        <button onClick={() => setSelectedPlaylistId(null)} className="inline-flex items-center gap-2 text-sm text-gray-400 hover:text-white">
                          <ArrowLeft size={17} /> Back to your library
                        </button>
                        <p className="mt-6 text-gray-400">This playlist is no longer available.</p>
                      </div>
                    );
                  }

                  return (
                    <>
                      <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
                        <button onClick={() => { setSelectedPlaylistId(null); setEditingPlaylist(false); }} className="inline-flex items-center gap-2 text-sm text-gray-400 transition hover:text-white">
                          <ArrowLeft size={17} /> Back to your library
                        </button>
                        <div className="flex flex-wrap items-center gap-2">
                          <button onClick={() => changePlaylistCover(activePlaylist.id)} className="inline-flex items-center gap-2 rounded-full border border-white/10 px-3 py-2 text-xs text-gray-300 transition hover:border-pink-500/40 hover:text-white">
                            <SlidersHorizontal size={14} /> Change cover
                          </button>
                          <button onClick={() => { setPlaylistNameDraft(activePlaylist.name); setEditingPlaylist((value) => !value); }} className="inline-flex items-center gap-2 rounded-full border border-white/10 px-3 py-2 text-xs text-gray-300 transition hover:border-pink-500/40 hover:text-white">
                            <Pencil size={14} /> Rename
                          </button>
                          <button onClick={() => { if (window.confirm(`Delete "${activePlaylist.name}"?`)) deletePlaylist(activePlaylist.id); }} className="inline-flex items-center gap-2 rounded-full border border-red-500/20 px-3 py-2 text-xs text-red-300 transition hover:bg-red-500/10">
                            <Trash2 size={14} /> Delete playlist
                          </button>
                        </div>
                      </div>

                      {editingPlaylist && (
                        <form onSubmit={(event) => { event.preventDefault(); renamePlaylist(activePlaylist.id); }} className="mb-5 flex flex-col gap-2 rounded-xl border border-pink-500/20 bg-[#14121b] p-3 sm:flex-row">
                          <input value={playlistNameDraft} onChange={(event) => setPlaylistNameDraft(event.target.value)} maxLength={50} autoFocus className="min-w-0 flex-1 rounded-lg border border-white/10 bg-black/30 px-3 py-2 text-sm outline-none focus:border-pink-500/50" aria-label="New playlist name" />
                          <button type="submit" disabled={!playlistNameDraft.trim()} className="inline-flex items-center justify-center gap-2 rounded-lg bg-pink-500 px-4 py-2 text-xs font-semibold disabled:opacity-40"><Check size={14} /> Save name</button>
                          <button type="button" onClick={() => setEditingPlaylist(false)} className="rounded-lg border border-white/10 px-4 py-2 text-xs text-gray-300">Cancel</button>
                        </form>
                      )}

                      <div className={`mb-6 flex min-h-32 w-full items-center gap-5 rounded-xl bg-gradient-to-br ${gradients[(activePlaylist.coverIndex ?? 0) % gradients.length]} p-5 shadow-lg shadow-black/10 sm:p-6`}>
                        <div className="flex h-20 w-20 shrink-0 items-center justify-center rounded-lg bg-black/15 shadow-inner sm:h-24 sm:w-24">
                          <ListMusic size={38} className="text-white/90 sm:hidden" />
                          <ListMusic size={44} className="hidden text-white/90 sm:block" />
                        </div>
                        <div className="min-w-0">
                          <p className="mb-1 text-[10px] font-semibold uppercase tracking-[0.18em] text-white/70">Playlist</p>
                          <h2 className="truncate text-2xl font-bold sm:text-3xl">{activePlaylist.name}</h2>
                          <p className="mt-1 text-xs text-white/75">{activePlaylist.songs.length} {activePlaylist.songs.length === 1 ? "track" : "tracks"}</p>
                        </div>
                      </div>

                      <SongGrid
                        songs={activePlaylist.songs}
                        artwork={songArtwork}
                        likedSongs={likedSongs}
                        savedSongs={savedSongs}
                        playlists={playlists}
                        onAddToPlaylist={addToPlaylist}
                        onLike={toggleLike}
                        onDislike={toggleDislike}
                        feedback={trackFeedback}
                        onSave={toggleSave}
                        onPlay={handlePlay}
                        onRemove={removeFromPlaylist}
                        onMoveSong={movePlaylistSong}
                        emptyTitle="This playlist is empty"
                        emptyText="Add songs from Discover or Explore using the Save menu."
                      />
                    </>
                  );
                })()
              ) : (
                <>
                  <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
                    <PageIntro eyebrow="YOUR MUSIC COLLECTION" title="Your Library" description="Your liked songs, saved tracks and playlists — all in one place." />
                    <button onClick={() => setShowCreatePlaylist((value) => !value)} className="mb-8 inline-flex items-center gap-2 rounded-full bg-pink-500 px-5 py-3 text-sm font-semibold text-white transition hover:bg-pink-400">
                      <Plus size={17} /> Create playlist
                    </button>
                  </div>

                  {showCreatePlaylist && (
                    <form onSubmit={createPlaylist} className="mb-8 flex flex-col gap-3 rounded-2xl border border-pink-500/20 bg-[#14121b] p-4 sm:flex-row">
                      <input
                        value={newPlaylistName}
                        onChange={(event) => setNewPlaylistName(event.target.value)}
                        placeholder="Give your playlist a name"
                        maxLength={50}
                        autoFocus
                        className="min-w-0 flex-1 rounded-xl border border-white/10 bg-black/30 px-4 py-3 text-sm text-white outline-none placeholder:text-gray-500 focus:border-pink-500/60"
                      />
                      <button type="submit" disabled={!newPlaylistName.trim()} className="rounded-xl bg-pink-500 px-5 py-3 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40">Create</button>
                      <button type="button" onClick={() => { setShowCreatePlaylist(false); setNewPlaylistName(""); }} className="rounded-xl border border-white/10 px-5 py-3 text-sm text-gray-300 hover:bg-white/5">Cancel</button>
                    </form>
                  )}

                  <div className="mb-10">
                    <h3 className="mb-4 text-lg font-bold">Collections</h3>
                    <div className="grid max-w-5xl grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
                      <button onClick={() => setSelectedPlaylistId("__liked__")} className="group flex min-h-28 items-center gap-3 overflow-hidden rounded-xl border border-white/10 bg-gradient-to-br from-[#45465f] via-[#51465f] to-[#76566f] p-4 text-left shadow-lg shadow-purple-950/10 transition duration-200 hover:-translate-y-0.5 hover:border-pink-300/40 hover:brightness-110">
                        <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-white/15"><Heart size={23} fill="white" /></div>
                        <div className="min-w-0"><p className="text-base font-bold">Liked Songs</p><p className="mt-1 text-xs text-white/75">{likedSongs.length} {likedSongs.length === 1 ? "track" : "tracks"}</p><p className="mt-1 text-[11px] text-white/55">Your favourites</p></div>
                      </button>

                      <button onClick={() => setSelectedPlaylistId("__saved__")} className="group flex min-h-28 items-center gap-3 overflow-hidden rounded-xl border border-white/10 bg-gradient-to-br from-[#315b65] via-[#344c62] to-[#51456d] p-4 text-left shadow-lg transition duration-200 hover:-translate-y-0.5 hover:border-pink-300/40 hover:brightness-110">
                        <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-white/15"><Bookmark size={23} /></div>
                        <div className="min-w-0"><p className="text-base font-bold">Saved Tracks</p><p className="mt-1 text-xs text-white/75">{savedSongs.length} {savedSongs.length === 1 ? "track" : "tracks"}</p><p className="mt-1 text-[11px] text-white/55">Your saved music</p></div>
                      </button>

                      {playlists.map((playlist, index) => (
                        <button key={playlist.id} onClick={() => setSelectedPlaylistId(playlist.id)} className={`group flex min-h-28 items-center gap-3 rounded-xl border border-white/[0.08] bg-gradient-to-br ${gradients[(playlist.coverIndex ?? index) % gradients.length]} p-4 text-left shadow-lg shadow-black/10 transition duration-200 hover:-translate-y-0.5 hover:border-white/20 hover:brightness-110`}>
                          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-lg bg-black/15"><ListMusic size={23} /></div>
                          <div className="min-w-0"><p className="truncate text-base font-bold">{playlist.name}</p><p className="mt-1 text-xs text-white/75">{playlist.songs.length} {playlist.songs.length === 1 ? "track" : "tracks"}</p><p className="mt-1 text-[11px] text-white/55">Playlist</p></div>
                        </button>
                      ))}

                      {playlists.length === 0 && (
                        <button onClick={() => setShowCreatePlaylist(true)} className="flex min-h-28 items-center justify-center gap-3 rounded-xl border border-dashed border-white/15 p-4 text-sm text-gray-400 transition hover:border-pink-500/40 hover:text-pink-300">
                          <Plus size={18} /> Create your first playlist
                        </button>
                      )}
                    </div>
                  </div>

                </>
              )}
            </section>
          )}

          {page === "Recently Played" && (
            <section>
              <PageIntro eyebrow="YOUR LISTENING ACTIVITY" title="Recently Played" description="Tracks you've played recently." />
              {recentHistoryLoading ? (
                <LoadingMessage text="Loading your listening history..." />
              ) : (
                <SongGrid songs={recentlyPlayed} artwork={songArtwork} likedSongs={likedSongs} savedSongs={savedSongs} playlists={playlists} onAddToPlaylist={addToPlaylist} playingSong={playingSong} onLike={toggleLike} onDislike={toggleDislike} feedback={trackFeedback} onSave={toggleSave} onPlay={handlePlay} emptyTitle="Nothing here yet" emptyText="Songs you play will appear here." />
              )}
            </section>
          )}

          {page === "Settings" && (
            <section className="max-w-3xl">
              <PageIntro
                eyebrow="ACCOUNT MANAGEMENT"
                title="Settings"
                description="Manage your MoodTunes sign-in details."
              />

              <div className="rounded-2xl border border-white/[0.07] bg-[#121219] p-6 sm:p-7">
                <div className="flex flex-col gap-4 border-b border-white/[0.07] pb-6 sm:flex-row sm:items-center sm:justify-between">
                  <div className="flex min-w-0 items-center gap-4">
                    <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-pink-500 to-purple-700 text-lg font-bold">{accountInitial}</div>
                    <div className="min-w-0">
                      <h3 className="font-semibold">Your account</h3>
                      <p className="mt-1 truncate text-sm text-gray-400">{accountEmail}</p>
                    </div>
                  </div>
                  <button onClick={handleLogout} className="inline-flex shrink-0 items-center justify-center gap-2 rounded-full border border-white/10 px-4 py-2.5 text-sm font-medium text-gray-300 transition hover:border-pink-500/40 hover:text-white">
                    <LogOut size={16} /> Log out
                  </button>
                </div>

                {accountActionError && <div role="alert" className="mt-5 rounded-xl border border-red-500/20 bg-red-500/5 px-4 py-3 text-sm text-red-300">{accountActionError}</div>}
                {accountActionMessage && <div role="status" className="mt-5 rounded-xl border border-emerald-500/20 bg-emerald-500/5 px-4 py-3 text-sm leading-6 text-emerald-300">{accountActionMessage}</div>}

                <div className="space-y-7 pt-6">
                  <form onSubmit={handleUpdatePassword} className="space-y-3">
                    <div>
                      <h3 className="font-semibold">Change password</h3>
                      <p className="mt-1 text-xs leading-5 text-gray-500">Enter your current password, then choose a new password with at least 8 characters.</p>
                    </div>
                    <div className="space-y-3">
                      <div className="relative">
                        <input
                          type={showCurrentPassword ? "text" : "password"}
                          required
                          value={currentAccountPassword}
                          onChange={(event) => setCurrentAccountPassword(event.target.value)}
                          placeholder="Current password"
                          autoComplete="current-password"
                          className="w-full rounded-xl border border-white/10 bg-black/25 px-4 py-3 pr-12 text-sm outline-none placeholder:text-gray-600 focus:border-pink-500/60"
                        />
                        <button
                          type="button"
                          onClick={() => setShowCurrentPassword((visible) => !visible)}
                          className="absolute inset-y-0 right-3 inline-flex items-center text-gray-500 transition hover:text-white"
                          aria-label={showCurrentPassword ? "Hide current password" : "Show current password"}
                          title={showCurrentPassword ? "Hide password" : "Show password"}
                        >
                          {showCurrentPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                        </button>
                      </div>
                      <div className="flex flex-col gap-3 sm:flex-row">
                        <div className="relative min-w-0 flex-1">
                          <input
                            type={showNewPassword ? "text" : "password"}
                            required
                            minLength={8}
                            value={newAccountPassword}
                            onChange={(event) => setNewAccountPassword(event.target.value)}
                            placeholder="New password"
                            autoComplete="new-password"
                            className="w-full rounded-xl border border-white/10 bg-black/25 px-4 py-3 pr-12 text-sm outline-none placeholder:text-gray-600 focus:border-pink-500/60"
                          />
                          <button
                            type="button"
                            onClick={() => setShowNewPassword((visible) => !visible)}
                            className="absolute inset-y-0 right-3 inline-flex items-center text-gray-500 transition hover:text-white"
                            aria-label={showNewPassword ? "Hide new password" : "Show new password"}
                            title={showNewPassword ? "Hide password" : "Show password"}
                          >
                            {showNewPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                          </button>
                        </div>
                        <button type="submit" disabled={accountActionLoading || !currentAccountPassword || newAccountPassword.length < 8} className="rounded-xl border border-white/10 px-5 py-3 text-sm font-semibold text-gray-200 transition hover:border-pink-500/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-50">
                          {accountActionLoading ? "Updating..." : "Update password"}
                        </button>
                      </div>
                    </div>
                  </form>

                  <div className="border-t border-red-500/15" />

                  <div className="space-y-3">
                    <div>
                      <h3 className="font-semibold text-red-300">Delete account</h3>
                      <p className="mt-1 text-xs leading-5 text-gray-500">Permanently delete your MoodTunes account. This cannot be undone. Your locally stored playlists and music collections in this browser are separate and may need to be cleared separately.</p>
                    </div>
                    <div className="flex flex-col gap-3 sm:flex-row">
                      <input value={confirmDeleteText} onChange={(event) => setConfirmDeleteText(event.target.value)} placeholder="Type DELETE to confirm" className="min-w-0 flex-1 rounded-xl border border-red-500/20 bg-black/25 px-4 py-3 text-sm outline-none placeholder:text-gray-600 focus:border-red-500/50" />
                      <button type="button" onClick={handleDeleteAccount} disabled={accountActionLoading || confirmDeleteText !== "DELETE"} className="inline-flex items-center justify-center gap-2 rounded-xl border border-red-500/30 px-5 py-3 text-sm font-semibold text-red-300 transition hover:bg-red-500/10 disabled:cursor-not-allowed disabled:opacity-40">
                        <Trash2 size={16} /> Delete account
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </section>
          )}

          <footer className="mt-14 border-t border-white/[0.06] py-6 text-center text-xs text-gray-600">Music meets machine learning. Powered by MoodTunes.</footer>
        </main>
      </div>
      {currentSong && (
        <div className="fixed bottom-0 left-0 right-0 z-40 border-t border-white/10 bg-[#101014]/[0.98] px-3 py-2 shadow-[0_-10px_35px_rgba(0,0,0,0.4)] backdrop-blur-xl md:left-64 md:px-6 md:py-3">
          <div className="mx-auto flex max-w-5xl flex-col gap-2 md:flex-row md:items-center md:gap-4">
            <div className="min-w-0 flex-1">
              <SpotifyEmbedPlayer
                key={currentSong.track_id}
                trackId={currentSong.track_id}
                trackName={currentSong.track_name}
                onQualifiedListen={handleQualifiedListen}
                onError={(error) => setPlayerMessage(error.message || "Spotify player could not be loaded.")}
              />
            </div>

            <div className="flex shrink-0 items-center justify-center gap-2">
              <button
                onClick={() => toggleLike(currentSong)}
                className={`inline-flex h-9 items-center gap-2 rounded-full border px-3 text-xs font-medium transition ${
                  trackFeedback[String(currentSong.track_id)] === 1
                    ? "border-pink-500/40 bg-pink-500/10 text-pink-400"
                    : "border-white/10 text-gray-300 hover:border-pink-500/40 hover:text-pink-400"
                }`}
                aria-label="Like currently selected song"
              >
                <Heart size={15} fill={trackFeedback[String(currentSong.track_id)] === 1 ? "currentColor" : "none"} />
                Like
              </button>

              <PlaylistSaveMenu
                song={currentSong}
                playlists={playlists}
                onAdd={addToPlaylist}
                buttonClass="inline-flex h-9 items-center gap-2 rounded-full border border-white/10 px-3 text-xs font-medium text-gray-300 transition hover:border-emerald-500/40 hover:text-emerald-400"
              />

              <button
                onClick={() => {
                  setCurrentSong(null);
                  setPlayingSong(null);
                  setPlayerMessage("");
                }}
                className="flex h-9 w-9 items-center justify-center rounded-full text-gray-500 transition hover:bg-white/5 hover:text-white"
                aria-label="Close music player"
                title="Close player"
              >
                <X size={17} />
              </button>
            </div>
          </div>

        </div>
      )}
    </div>
  );
}


function LandingScreen({ onGetStarted, onLogin }) {
  const landingMoods = [
    { name: "Happy", icon: Sun, tint: "from-amber-400/25 to-orange-500/5" },
    { name: "Calm", icon: Leaf, tint: "from-emerald-400/25 to-teal-500/5" },
    { name: "Sad", icon: CloudRain, tint: "from-blue-400/25 to-indigo-500/5" },
    { name: "Energetic", icon: Zap, tint: "from-pink-400/25 to-rose-500/5" },
    { name: "Focus", icon: MoonStar, tint: "from-violet-400/25 to-purple-500/5" },
  ];

  return (
    <div className="relative min-h-screen overflow-hidden bg-[#08080d] text-white">
      <div className="pointer-events-none absolute -left-40 top-20 h-[30rem] w-[30rem] rounded-full bg-pink-600/15 blur-[120px]" />
      <div className="pointer-events-none absolute -right-40 top-[-8rem] h-[34rem] w-[34rem] rounded-full bg-violet-600/15 blur-[130px]" />
      <div className="pointer-events-none absolute bottom-[-12rem] left-1/3 h-[28rem] w-[28rem] rounded-full bg-fuchsia-500/10 blur-[120px]" />

      <header className="relative z-10 mx-auto flex max-w-7xl items-center justify-between px-5 py-6 sm:px-8 lg:px-12">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-pink-500 to-fuchsia-700 shadow-lg shadow-pink-500/20">
            <Headphones size={23} />
          </div>
          <span className="text-xl font-bold tracking-tight">Mood<span className="text-pink-400">Tunes</span></span>
        </div>
        <nav className="flex items-center gap-3">
          <button onClick={onLogin} className="rounded-full px-4 py-2.5 text-sm font-semibold text-gray-300 transition hover:text-white">
            Log in
          </button>
          <button onClick={onGetStarted} className="rounded-full bg-white px-5 py-2.5 text-sm font-bold text-[#111018] transition hover:bg-pink-100">
            Get started
          </button>
        </nav>
      </header>

      <main className="relative z-10 mx-auto max-w-7xl px-5 pb-16 pt-10 sm:px-8 sm:pt-16 lg:px-12 lg:pt-20">
        <section className="grid items-center gap-14 lg:grid-cols-[1.05fr_0.95fr] lg:gap-10">
          <motion.div initial={{ opacity: 0, y: 22 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.65 }}>
            <div className="mb-6 inline-flex items-center gap-2 rounded-full border border-pink-400/20 bg-pink-400/[0.08] px-4 py-2 text-xs font-semibold tracking-wide text-pink-200">
              <Sparkles size={14} /> MUSIC THAT MOVES WITH YOUR MOOD
            </div>
            <h1 className="max-w-3xl text-5xl font-bold leading-[1.08] tracking-tight sm:text-6xl lg:text-7xl">
              Find the music that
              <span className="mt-2 block bg-gradient-to-r from-pink-300 via-fuchsia-300 to-violet-300 bg-clip-text text-transparent">
                feels like you.
              </span>
            </h1>
            <p className="mt-7 max-w-xl text-base leading-8 text-gray-400 sm:text-lg">
              Some days call for a little sunshine. Others need a slower rhythm.
              Discover songs through your mood and find your next favourite track.
            </p>
            <div className="mt-9 flex flex-col gap-3 sm:flex-row">
              <button onClick={onGetStarted} className="group inline-flex items-center justify-center gap-3 rounded-full bg-gradient-to-r from-pink-500 to-fuchsia-600 px-7 py-4 text-sm font-bold shadow-xl shadow-pink-950/30 transition hover:-translate-y-0.5 hover:from-pink-400 hover:to-fuchsia-500">
                Start listening <ChevronRight size={18} className="transition group-hover:translate-x-1" />
              </button>
              <button onClick={onLogin} className="rounded-full border border-white/15 bg-white/[0.04] px-7 py-4 text-sm font-semibold text-gray-200 transition hover:border-pink-300/40 hover:bg-white/[0.08]">
                I already have an account
              </button>
            </div>
            <div className="mt-10 flex flex-wrap items-center gap-x-6 gap-y-3 text-xs text-gray-500">
              <span className="inline-flex items-center gap-2"><Music2 size={15} className="text-pink-300" /> Mood-based discovery</span>
              <span className="inline-flex items-center gap-2"><Sparkles size={15} className="text-violet-300" /> Similar-song recommendations</span>
            </div>
          </motion.div>

          <motion.div initial={{ opacity: 0, scale: 0.94, y: 16 }} animate={{ opacity: 1, scale: 1, y: 0 }} transition={{ duration: 0.75, delay: 0.12 }} className="relative mx-auto w-full max-w-xl">
            <div className="absolute inset-8 rounded-full bg-gradient-to-br from-pink-500/30 to-violet-600/30 blur-3xl" />
            <div className="relative overflow-hidden rounded-[2rem] border border-white/10 bg-gradient-to-br from-[#211529] via-[#171321] to-[#101019] p-5 shadow-2xl shadow-black/40 sm:p-7">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-[10px] font-bold uppercase tracking-[0.22em] text-pink-300">Your daily soundtrack</p>
                  <h2 className="mt-2 text-xl font-bold sm:text-2xl">How are you feeling?</h2>
                </div>
                <div className="flex h-11 w-11 items-center justify-center rounded-2xl border border-white/10 bg-white/[0.06] text-pink-200">
                  <AudioWaveformFallback />
                </div>
              </div>

              <div className="mt-7 grid grid-cols-2 gap-3 sm:grid-cols-3">
                {landingMoods.map(({ name, icon: Icon, tint }, index) => (
                  <motion.div key={name} whileHover={{ y: -4 }} className={`relative min-h-32 overflow-hidden rounded-2xl border border-white/[0.08] bg-gradient-to-br ${tint} p-4 ${index === 4 ? "col-span-2 sm:col-span-1" : ""}`}>
                    <Icon size={25} className="text-white/90" />
                    <p className="absolute bottom-4 left-4 text-sm font-bold">{name}</p>
                    <div className="absolute -bottom-8 -right-5 h-20 w-20 rounded-full border border-white/10" />
                  </motion.div>
                ))}
              </div>

              <div className="mt-5 rounded-2xl border border-white/10 bg-black/20 p-4">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-gray-500">A better way to discover</p>
                    <p className="mt-1 text-sm font-semibold">Your mood. Your music.</p>
                  </div>
                  <div className="flex h-10 w-10 items-center justify-center rounded-full bg-pink-500 text-white shadow-lg shadow-pink-500/20">
                    <Play size={17} fill="currentColor" />
                  </div>
                </div>
                <div className="mt-4 flex h-9 items-end gap-1.5">
                  {[30, 52, 38, 76, 48, 92, 58, 42, 70, 35, 83, 54, 96, 44, 68, 34, 76, 50, 88, 40, 62, 30, 72, 46].map((height, index) => (
                    <motion.span key={index} initial={{ height: 4 }} animate={{ height: `${height}%` }} transition={{ duration: 0.6, delay: index * 0.018 }} className="flex-1 rounded-full bg-gradient-to-t from-violet-500 to-pink-300" />
                  ))}
                </div>
              </div>
            </div>
            <div className="mt-4 rounded-2xl border border-white/10 bg-[#191421]/80 px-4 py-3 sm:mx-3">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-gray-500">Discover by feeling</p>
              <p className="mt-1 text-sm font-bold text-pink-200">A soundtrack for every you.</p>
            </div>
          </motion.div>
        </section>

        <section className="mt-28 border-t border-white/[0.08] pt-12">
          <div className="mx-auto max-w-2xl text-center">
            <p className="text-xs font-bold uppercase tracking-[0.2em] text-pink-300">A little more than playlists</p>
            <h2 className="mt-3 text-3xl font-bold tracking-tight sm:text-4xl">Discover music in your own way.</h2>
            <p className="mt-4 text-sm leading-7 text-gray-400">Explore a mood, find tracks with a similar sound, and build a library around the music you love.</p>
          </div>
          <div className="mt-9 grid gap-4 md:grid-cols-3">
            {[
              { icon: Sun, title: "Choose a mood", text: "Start with Happy, Calm, Sad, Energetic or Focus and explore a curated set of recommendations." },
              { icon: Compass, title: "Find your next track", text: "Search the catalogue and discover songs with audio characteristics similar to a track you enjoy." },
              { icon: Heart, title: "Make it yours", text: "Listen to tracks, like songs, save favourites and organise music into playlists to shape your personal recommendations." },
            ].map(({ icon: Icon, title, text }, index) => (
              <motion.article key={title} initial={{ opacity: 0, y: 14 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: index * 0.08 }} className="rounded-2xl border border-white/[0.08] bg-white/[0.025] p-6 transition hover:border-pink-400/25 hover:bg-white/[0.04]">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-pink-500/10 text-pink-300"><Icon size={21} /></div>
                <h3 className="mt-5 text-lg font-bold">{title}</h3>
                <p className="mt-2 text-sm leading-7 text-gray-400">{text}</p>
              </motion.article>
            ))}
          </div>
        </section>

        <section className="mt-16 overflow-hidden rounded-3xl border border-violet-300/15 bg-gradient-to-br from-[#21152b] via-[#171321] to-[#11121d] p-7 sm:p-10 lg:p-12">
          <div className="grid items-center gap-8 lg:grid-cols-[1.1fr_0.9fr]">
            <div>
              <div className="inline-flex items-center gap-2 rounded-full border border-violet-300/20 bg-violet-300/[0.08] px-3 py-2 text-[11px] font-bold uppercase tracking-[0.16em] text-violet-200">
                <Sparkles size={14} /> The intelligence behind your soundtrack
              </div>
              <h2 className="mt-5 max-w-xl text-3xl font-bold leading-tight tracking-tight sm:text-4xl">
                Not just what is popular. <span className="bg-gradient-to-r from-pink-300 to-violet-300 bg-clip-text text-transparent">What fits your vibe.</span>
              </h2>
              <p className="mt-4 max-w-2xl text-sm leading-7 text-gray-300/75 sm:text-base">
                MoodTunes uses audio-feature analysis and recommendation algorithms to make music discovery more personal. It looks at characteristics such as energy, danceability, valence and tempo to match tracks to a mood or sound. Made for You also uses your listening history, likes, dislikes, saved tracks and playlists to build an overall music preference profile.
              </p>
              <p className="mt-3 text-xs leading-6 text-gray-500">
                Curious about the technology? Explore <span className="font-semibold text-pink-200">Know How It Works</span> for a closer look at the recommendation approach.
              </p>
            </div>
            <div className="grid grid-cols-2 gap-3">
              {[
                { label: "Audio features", value: "Understand the sound", icon: Music2 },
                { label: "Similarity", value: "Discover related tracks", icon: Compass },
                { label: "Mood profiles", value: "Explore by feeling", icon: Heart },
                { label: "Listening & feedback", value: "Shape your soundtrack", icon: SlidersHorizontal },
              ].map(({ label, value, icon: Icon }) => (
                <div key={label} className="rounded-2xl border border-white/[0.08] bg-black/20 p-4 sm:p-5">
                  <Icon size={19} className="text-pink-300" />
                  <p className="mt-4 text-xs font-semibold text-gray-400">{label}</p>
                  <p className="mt-1 text-sm font-bold leading-5 text-white">{value}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <section className="mt-16 flex flex-col items-center justify-between gap-5 rounded-3xl border border-pink-400/15 bg-gradient-to-r from-pink-500/[0.12] via-fuchsia-500/[0.07] to-violet-500/[0.12] p-7 text-center sm:flex-row sm:text-left sm:p-9">
          <div>
            <h2 className="text-2xl font-bold">Ready to find your sound?</h2>
            <p className="mt-2 text-sm text-gray-400">Your next favourite track might be one mood away.</p>
          </div>
          <button onClick={onGetStarted} className="shrink-0 rounded-full bg-white px-6 py-3.5 text-sm font-bold text-[#111018] transition hover:bg-pink-100">
            Get started <ChevronRight size={16} className="ml-1 inline" />
          </button>
        </section>

        <footer className="mt-14 flex flex-col items-center justify-between gap-3 border-t border-white/[0.08] pt-6 text-xs text-gray-600 sm:flex-row">
          <span className="font-semibold text-gray-400">Mood<span className="text-pink-400">Tunes</span></span>
          <span>Music meets machine learning. Powered by MoodTunes.</span>
        </footer>
      </main>
    </div>
  );
}

function AudioWaveformFallback() {
  return (
    <div className="flex h-5 items-center gap-0.5" aria-hidden="true">
      {[7, 14, 10, 19, 12].map((height, index) => (
        <span key={index} className="w-1 rounded-full bg-pink-300" style={{ height }} />
      ))}
    </div>
  );
}

function AuthScreen({
  mode, setMode, email, setEmail, password, setPassword,
  showPassword, setShowPassword, loading, error, message, onSubmit, onBack,
}) {
  const isSignup = mode === "signup";
  const intro = isSignup
    ? {
        eyebrow: "YOUR SOUNDTRACK STARTS HERE",
        title: "Make room for music that feels right.",
        description: "Explore by mood, discover similar songs and start building a library of tracks you love.",
      }
    : {
        eyebrow: "WELCOME BACK",
        title: "Good music. Good to have you back.",
        description: "Explore by mood, discover similar songs and keep the tracks you love close.",
      };

  return (
    <div className="relative min-h-screen overflow-hidden bg-[#08080d] px-4 py-6 text-white sm:px-6">
      <div className="pointer-events-none absolute -left-40 top-[-10rem] h-[34rem] w-[34rem] rounded-full bg-pink-600/15 blur-[120px]" />
      <div className="pointer-events-none absolute -right-40 bottom-[-12rem] h-[34rem] w-[34rem] rounded-full bg-violet-600/15 blur-[130px]" />

      <div className="relative z-10 mx-auto flex min-h-[calc(100vh-3rem)] w-full max-w-6xl items-center">
        <div className="grid w-full overflow-hidden rounded-[2rem] border border-white/[0.09] bg-[#111018]/90 shadow-2xl shadow-black/40 lg:grid-cols-[1.02fr_0.98fr]">
          <aside className="relative hidden min-h-[650px] flex-col justify-between overflow-hidden bg-gradient-to-br from-[#35152f] via-[#21152d] to-[#111321] p-10 lg:flex xl:p-14">
            <div className="absolute -right-24 top-20 h-72 w-72 rounded-full border border-white/10" />
            <div className="absolute -right-10 top-36 h-44 w-44 rounded-full border border-white/10" />
            <div className="absolute -bottom-32 -left-20 h-96 w-96 rounded-full bg-pink-500/15 blur-3xl" />
            <div className="relative flex items-center gap-3">
              <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-pink-500 shadow-lg shadow-pink-500/25"><Headphones size={23} /></div>
              <span className="text-xl font-bold">Mood<span className="text-pink-300">Tunes</span></span>
            </div>

            <div className="relative max-w-lg">
              <p className="mb-4 text-xs font-bold uppercase tracking-[0.22em] text-pink-200">
                {intro.eyebrow}
              </p>
              <motion.div
                key={mode}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.35 }}
              >
                <h1 className="text-5xl font-bold leading-[1.1] tracking-tight xl:text-6xl">
                  {intro.title}
                </h1>
                <p className="mt-6 max-w-md text-sm leading-7 text-gray-300/75">
                  {intro.description}
                </p>
              </motion.div>
            </div>

            <div className="relative flex items-center justify-between border-t border-white/10 pt-5 text-xs text-gray-400">
              <span>Music meets machine learning.</span>
              <span className="inline-flex items-center gap-2"><Sparkles size={14} className="text-pink-300" /> Find your flow</span>
            </div>
          </aside>

          <section className="flex min-h-[650px] flex-col justify-center p-6 sm:p-10 lg:p-12 xl:p-16">
            <div className="mb-9 flex items-center justify-between">
              <button onClick={onBack} className="inline-flex items-center gap-2 text-sm text-gray-400 transition hover:text-white">
                <ArrowLeft size={16} /> Back to home
              </button>
              <div className="flex items-center gap-2 lg:hidden">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-pink-500"><Headphones size={19} /></div>
                <span className="font-bold">Mood<span className="text-pink-400">Tunes</span></span>
              </div>
            </div>

            <div className="mx-auto w-full max-w-md">
              <div className="mb-8">
                <p className="mb-3 text-xs font-bold uppercase tracking-[0.2em] text-pink-400">{isSignup ? "JOIN THE EXPERIENCE" : "WELCOME BACK"}</p>
                <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">{isSignup ? "Create your account" : "Log in to MoodTunes"}</h2>
                <p className="mt-3 text-sm leading-6 text-gray-400">
                  {isSignup ? "Create an account and start building a soundtrack that feels like you." : "Your music space is waiting. Sign in and pick up where you left off."}
                </p>
              </div>

              <div className="mb-7 grid grid-cols-2 rounded-xl border border-white/10 bg-black/20 p-1">
                <button type="button" onClick={() => setMode("login")} className={`rounded-lg py-2.5 text-sm font-semibold transition ${!isSignup ? "bg-white/10 text-white shadow" : "text-gray-500 hover:text-gray-200"}`}>Log in</button>
                <button type="button" onClick={() => setMode("signup")} className={`rounded-lg py-2.5 text-sm font-semibold transition ${isSignup ? "bg-white/10 text-white shadow" : "text-gray-500 hover:text-gray-200"}`}>Create account</button>
              </div>

              <form onSubmit={onSubmit} className="space-y-5">
                <div>
                  <label htmlFor="auth-email" className="mb-2 block text-xs font-semibold text-gray-300">Email address</label>
                  <div className="relative">
                    <Mail size={17} className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-500" />
                    <input
                      id="auth-email" type="email" autoComplete="email" required
                      value={email} onChange={(event) => setEmail(event.target.value)}
                      placeholder="you@example.com"
                      className="w-full rounded-xl border border-white/10 bg-black/25 py-4 pl-11 pr-4 text-sm outline-none transition placeholder:text-gray-600 focus:border-pink-400/60 focus:ring-2 focus:ring-pink-400/10"
                    />
                  </div>
                </div>

                <div>
                  <label htmlFor="auth-password" className="mb-2 block text-xs font-semibold text-gray-300">Password</label>
                  <div className="relative">
                    <Lock size={17} className="absolute left-4 top-1/2 -translate-y-1/2 text-gray-500" />
                    <input
                      id="auth-password" type={showPassword ? "text" : "password"}
                      autoComplete={isSignup ? "new-password" : "current-password"}
                      required minLength={isSignup ? 8 : undefined} value={password}
                      onChange={(event) => setPassword(event.target.value)}
                      placeholder={isSignup ? "At least 8 characters" : "Enter your password"}
                      className="w-full rounded-xl border border-white/10 bg-black/25 py-4 pl-11 pr-12 text-sm outline-none transition placeholder:text-gray-600 focus:border-pink-400/60 focus:ring-2 focus:ring-pink-400/10"
                    />
                    <button
                      type="button" onClick={() => setShowPassword((value) => !value)}
                      className="absolute right-4 top-1/2 -translate-y-1/2 text-gray-500 transition hover:text-white"
                      aria-label={showPassword ? "Hide password" : "Show password"}
                    >
                      {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
                    </button>
                  </div>
                  {isSignup && <p className="mt-2 text-[11px] text-gray-500">Use at least 8 characters.</p>}
                </div>

                {error && <div role="alert" className="rounded-xl border border-red-500/20 bg-red-500/5 px-4 py-3 text-xs leading-5 text-red-300">{error}</div>}
                {message && <div role="status" className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 px-4 py-3 text-xs leading-5 text-emerald-300">{message}</div>}

                <button type="submit" disabled={loading} className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-pink-500 to-fuchsia-600 px-5 py-4 text-sm font-bold text-white shadow-lg shadow-pink-950/25 transition hover:from-pink-400 hover:to-fuchsia-500 disabled:cursor-not-allowed disabled:opacity-60">
                  {loading ? "Please wait..." : isSignup ? "Create account" : "Log in"}
                  {!loading && <ChevronRight size={17} />}
                </button>
              </form>

              <p className="mt-8 text-center text-xs leading-6 text-gray-500">
                By continuing, you agree to use MoodTunes responsibly. Your account details are used to manage your sign-in.
              </p>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

function PageIntro({ eyebrow, title, description }) {
  return (
    <div className="mb-8 max-w-3xl">
      {eyebrow && (
        <p className="mb-3 text-xs font-bold uppercase tracking-[0.18em] text-pink-400">
          {eyebrow}
        </p>
      )}
      <h1 className="text-3xl font-bold leading-tight sm:text-4xl">{title}</h1>
      {description && (
        <p className="mt-3 text-sm leading-7 text-gray-400 sm:text-base">
          {description}
        </p>
      )}
    </div>
  );
}

function LoadingMessage({ text = "Loading..." }) {
  return (
    <div className="flex items-center gap-3 rounded-2xl border border-white/[0.06] bg-[#121219] px-5 py-6 text-sm text-gray-400">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-pink-400/30 border-t-pink-400" />
      {text}
    </div>
  );
}

function ErrorMessage({ message }) {
  return (
    <div role="alert" className="rounded-xl border border-red-500/20 bg-red-500/5 px-4 py-3 text-sm leading-6 text-red-300">
      {message}
    </div>
  );
}

function PlaylistSaveMenu({ song, playlists = [], onAdd, buttonClass = "" }) {
  const [addedPlaylistId, setAddedPlaylistId] = useState(null);

  return (
    <details className="relative">
      <summary className={`${buttonClass} list-none cursor-pointer [&::-webkit-details-marker]:hidden`}>
        <Bookmark size={15} />
        Save
        <ChevronDown size={13} className="opacity-60" />
      </summary>
      <div className="absolute bottom-full right-0 z-[60] mb-2 w-56 overflow-hidden rounded-xl border border-white/10 bg-[#1a1922] p-2 shadow-2xl">
        <p className="px-2 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-gray-500">
          Add to playlist
        </p>
        {playlists.length > 0 ? (
          playlists.map((playlist) => {
            const alreadyAdded = playlist.songs.some((item) => item.track_id === song.track_id);
            const justAdded = addedPlaylistId === playlist.id;
            return (
              <button
                key={playlist.id}
                type="button"
                disabled={alreadyAdded}
                onClick={(event) => {
                  onAdd(song, playlist.id);
                  setAddedPlaylistId(playlist.id);
                  event.currentTarget.closest("details")?.removeAttribute("open");
                }}
                className="flex w-full items-center justify-between rounded-lg px-2 py-2 text-left text-xs text-gray-200 transition hover:bg-white/10 disabled:cursor-default disabled:text-emerald-400"
              >
                <span className="truncate">{playlist.name}</span>
                {alreadyAdded || justAdded ? (
                  <span className="ml-2 text-[10px] text-emerald-400">Added</span>
                ) : (
                  <Plus size={14} />
                )}
              </button>
            );
          })
        ) : (
          <div className="px-2 py-2">
            <p className="text-xs leading-5 text-gray-400">You haven't created a playlist yet.</p>
            <p className="mt-1 text-[11px] text-pink-400">Open Your Library and create one first.</p>
          </div>
        )}
      </div>
    </details>
  );
}

function SongGrid({ songs, artwork, likedSongs, savedSongs, playlists = [], onAddToPlaylist, onRemove, onMoveSong, playingSong, onLike, onDislike, feedback = {}, onSave, onPlay, emptyTitle = "No songs found", emptyText = "Try exploring some music first." }) {
  if (!songs.length) {
    return <div className="rounded-2xl border border-white/[0.06] bg-[#121219] px-5 py-14 text-center"><Music2 size={34} className="mx-auto mb-4 text-gray-600" /><h3 className="font-semibold">{emptyTitle}</h3><p className="mt-2 text-sm text-gray-500">{emptyText}</p></div>;
  }

  return (
    <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 xl:grid-cols-6">
      {songs.map((song, index) => {
        const isLiked = feedback[String(song.track_id)] === 1 || likedSongs.some((item) => item.track_id === song.track_id);
        const isDisliked = feedback[String(song.track_id)] === -1;
        const isSaved = savedSongs.some((item) => item.track_id === song.track_id);
        return (
          <motion.div key={song.track_id} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="group min-w-0 rounded-2xl border border-white/[0.06] bg-[#121219] p-3 transition hover:border-pink-500/30 hover:bg-[#181820]">
            <div className={`relative flex aspect-square items-center justify-center overflow-hidden rounded-xl bg-gradient-to-br ${gradients[index % gradients.length]}`}>
              {artwork[song.track_id] ? <img src={artwork[song.track_id]} alt={`${song.track_name} album artwork`} className="h-full w-full object-cover transition duration-500 group-hover:scale-105" /> : <Music2 size={42} className="text-white/60" />}
              <button onClick={() => onPlay(song)} className="absolute bottom-3 right-3 flex h-10 w-10 items-center justify-center rounded-full bg-pink-500 text-white shadow-lg shadow-pink-500/30 opacity-0 transition group-hover:opacity-100" aria-label={`Open ${song.track_name} in Spotify player`}>
                <Play size={18} fill="currentColor" />
              </button>
            </div>
            <div className="mt-3 min-w-0"><h3 className="truncate text-sm font-semibold">{song.track_name}</h3><p className="mt-1 truncate text-xs text-gray-500">{song.artists}</p></div>
            <p className="mt-3 truncate text-[10px] text-gray-500">{Array.isArray(song.genres) ? song.genres.join(", ") : song.genres || "Music"}</p>
            <div className="mt-3 flex items-center justify-between border-t border-white/[0.06] pt-3">
              <div className="flex items-center gap-3">
                <button onClick={() => onLike?.(song)} className={`flex items-center gap-1.5 text-xs transition ${isLiked ? "text-pink-500" : "text-gray-500 hover:text-pink-400"}`} aria-label={isLiked ? "Unlike song" : "Like song"} title="Like"><Heart size={17} fill={isLiked ? "currentColor" : "none"} /></button>
                <button onClick={() => onDislike?.(song)} className={`flex items-center gap-1.5 text-xs transition ${isDisliked ? "text-red-400" : "text-gray-500 hover:text-red-400"}`} aria-label={isDisliked ? "Remove dislike" : "Dislike song"} title="Not for me"><ThumbsDown size={16} /></button>
              </div>
              <details className="relative">
                <summary className="flex cursor-pointer list-none items-center gap-1.5 text-xs text-gray-500 transition hover:text-emerald-400 [&::-webkit-details-marker]:hidden">
                  <Bookmark size={17} />
                  Save
                </summary>
                <div className="absolute bottom-full right-0 z-30 mb-2 w-52 overflow-hidden rounded-xl border border-white/10 bg-[#1a1922] p-2 shadow-2xl">
                  <button
                    type="button"
                    onClick={(event) => {
                      onSave?.(song);
                      event.currentTarget.closest("details")?.removeAttribute("open");
                    }}
                    className="flex w-full items-center justify-between rounded-lg px-2 py-2 text-left text-xs text-gray-200 transition hover:bg-white/10"
                  >
                    <span>{isSaved ? "Remove from saved tracks" : "Save to your library"}</span>
                    <Bookmark size={14} className={isSaved ? "text-emerald-400" : ""} />
                  </button>
                  <div className="my-1 border-t border-white/10" />
                  <p className="px-2 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-gray-500">Add to playlist</p>
                  {playlists.length > 0 ? (
                    playlists.map((playlist) => {
                      const alreadyAdded = playlist.songs.some((item) => item.track_id === song.track_id);
                      return (
                        <button
                          key={playlist.id}
                          type="button"
                          disabled={alreadyAdded}
                          onClick={(event) => {
                            onAddToPlaylist?.(song, playlist.id);
                            event.currentTarget.closest("details")?.removeAttribute("open");
                          }}
                          className="flex w-full items-center justify-between rounded-lg px-2 py-2 text-left text-xs text-gray-200 transition hover:bg-white/10 disabled:cursor-default disabled:text-emerald-400"
                        >
                          <span className="truncate">{playlist.name}</span>
                          {alreadyAdded ? <span className="ml-2 text-[10px]">Added</span> : <Plus size={14} />}
                        </button>
                      );
                    })
                  ) : (
                    <p className="px-2 py-2 text-xs leading-5 text-gray-400">Create a playlist in Your Library first.</p>
                  )}
                </div>
              </details>
            </div>
            {onRemove && (
              <div className="mt-3 flex items-center justify-between gap-2">
                <div className="flex items-center gap-1">
                  <button
                    onClick={() => onMoveSong?.(song, -1)}
                    disabled={index === 0}
                    className="rounded-md border border-white/10 p-1.5 text-gray-400 transition hover:text-white disabled:cursor-not-allowed disabled:opacity-25"
                    aria-label={`Move ${song.track_name} up`}
                    title="Move up"
                  >
                    <ChevronUp size={14} />
                  </button>
                  <button
                    onClick={() => onMoveSong?.(song, 1)}
                    disabled={index === songs.length - 1}
                    className="rounded-md border border-white/10 p-1.5 text-gray-400 transition hover:text-white disabled:cursor-not-allowed disabled:opacity-25"
                    aria-label={`Move ${song.track_name} down`}
                    title="Move down"
                  >
                    <ChevronDown size={14} />
                  </button>
                </div>
                <button onClick={() => onRemove(song)} className="text-[11px] text-red-300 hover:text-red-200">Remove</button>
              </div>
            )}
          </motion.div>
        );
      })}
    </div>
  );
}

export default App;
