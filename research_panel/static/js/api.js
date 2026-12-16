/* PhishGuard TR — fetch wrapper */
(function (global) {
  "use strict";
  const PG = (global.PG = global.PG || {});

  PG.api = async function api(path, opts) {
    const res = await fetch(path, {
      ...opts,
      headers: {
        ...(opts && opts.body ? { "Content-Type": "application/json" } : {}),
        ...(opts && opts.headers),
      },
    });
    const data = await res.json().catch(() => ({ error: "invalid_json_response" }));
    if (!res.ok) {
      const err = new Error(data.message || data.error || res.statusText);
      err.payload = data;
      err.status = res.status;
      throw err;
    }
    return data;
  };
})(window);
