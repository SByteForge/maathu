// Talks to the Maathu API server (indic-lab/server.py).
import { File } from 'expo-file-system';

// API_URL = your Mac's Wi-Fi address. Find it with: ipconfig getifaddr en0
export const API_URL = 'http://192.168.1.9:8000';

const TIMEOUT_MS = 30_000;

export type TranslationResult = {
  kannada: string;
  english: string;
  timings_ms: { transcribe: number; translate: number };
};

/** Upload a recording and get back the Kannada transcript + English translation. */
export async function translateSpeech(fileUri: string): Promise<TranslationResult> {
  const form = new FormData();
  // Expo's fetch only accepts real file objects in a form, not the old
  // React Native { uri, name, type } trick. expo-file-system's File is one.
  form.append('audio', new File(fileUri));

  // Give up if the server doesn't answer in time, instead of spinning forever.
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);

  try {
    // No Content-Type header on purpose: fetch sets it with the right multipart boundary.
    const res = await fetch(`${API_URL}/v1/translate-speech`, {
      method: 'POST',
      body: form,
      signal: controller.signal,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error(body?.detail ?? `Server error ${res.status}`);
    }
    return (await res.json()) as TranslationResult;
  } finally {
    clearTimeout(timer);
  }
}
