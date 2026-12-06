// Keep a single push-to-talk connection warm. The workspace speaks authoritative
// server snapshots locally so model audio never overlaps the exact price readback.
export async function connectLive(sessionId, { onSnapshot } = {}) {
  const url = new URL("/ws/voice", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  url.searchParams.set("push_to_talk", "true");
  url.searchParams.set("client_readback", "true");
  url.searchParams.set("async_confirm", "true");
  if (sessionId) url.searchParams.set("session_id", sessionId);
  const socket = new WebSocket(url);
  let ready, fail, turn, latest, timer, emptyReplyTimer;
  const connected = new Promise((resolve, reject) => {
    ready = resolve;
    fail = reject;
  });
  const unavailable = () =>
    new Error("The voice connection closed. Check the current quote before recording again.");
  function close() {
    if (socket.readyState < WebSocket.CLOSING) socket.close();
  }
  function interrupt(error) {
    clearTimeout(timer);
    clearTimeout(emptyReplyTimer);
    fail(error);
    turn?.reject(error);
    turn = null;
  }
  socket.onclose = socket.onerror = () => interrupt(unavailable());
  socket.onmessage = ({ data }) => {
    if (typeof data !== "string") return;
    const { type, payload } = JSON.parse(data);
    if (type === "snapshot") {
      latest = payload;
      if (payload.mode !== "live") {
        fail(unavailable());
        close();
        return;
      }
      ready(payload);
      if (turn) {
        turn.snapshot = payload;
        if (turn.ended && turn.transcript) finishTurn();
      } else {
        onSnapshot?.(payload);
      }
    } else if (type === "transcript" && turn && payload.speaker === "coordinator") {
      turn.transcript = payload.text;
      if (turn.ended && turn.snapshot) finishTurn();
    } else if (type === "empty_audio" && turn?.ended) {
      finishTurn();
    } else if (type === "turn_complete" && turn?.ended) {
      if (turn.transcript || turn.snapshot) finishTurn();
      else if (!emptyReplyTimer) {
        const pending = turn;
        // Vertex can deliver a transcript or tool result after an empty completion frame.
        emptyReplyTimer = setTimeout(() => {
          if (turn === pending) finishTurn();
        }, 2500);
      }
    } else if (type === "error") {
      interrupt(new Error(payload.detail));
      close();
    }
  };
  function finishTurn(recovered = false) {
    clearTimeout(timer);
    clearTimeout(emptyReplyTimer);
    emptyReplyTimer = null;
    turn.resolve({ snapshot: turn.snapshot, transcript: turn.transcript, recovered });
    turn = null;
  }

  timer = setTimeout(() => {
    fail(unavailable());
    close();
  }, 8000);
  try {
    await connected;
  } finally {
    clearTimeout(timer);
  }
  return {
    initial: latest,
    get open() {
      return socket.readyState === WebSocket.OPEN;
    },
    close,
    start(allowApproval) {
      if (!allowApproval) socket.send(JSON.stringify({ type: "readback_interrupted" }));
      const result = new Promise((resolve, reject) => {
        turn = { resolve, reject };
      });
      // A disconnect can occur while the coordinator is still speaking.
      result.catch(() => {});
      return {
        packet(data) {
          if (socket.readyState === WebSocket.OPEN) socket.send(data);
        },
        end() {
          if (turn && socket.readyState === WebSocket.OPEN) {
            turn.ended = true;
            socket.send(JSON.stringify({ type: "audio_end" }));
            timer = setTimeout(() => {
              if (turn.snapshot) finishTurn(true);
              else
                interrupt(
                  new Error("The voice reply didn’t come through. Tap the mic or type to continue."),
                );
              close();
            }, 35000);
          }
          return result;
        },
      };
    },
  };
}
