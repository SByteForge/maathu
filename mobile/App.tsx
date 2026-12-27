import { useState } from 'react';
import { StatusBar } from 'expo-status-bar';
import { ActivityIndicator, Button, Linking, Pressable, StyleSheet, Text, View } from 'react-native';
import {
  AudioModule,
  RecordingPresets,
  setAudioModeAsync,
  useAudioPlayer,
  useAudioRecorder,
  useAudioRecorderState,
} from 'expo-audio';
import * as Speech from 'expo-speech';
import { translateSpeech, type TranslationResult } from './src/api';

type MicStatus = 'unknown' | 'granted' | 'denied';
type Phase = 'idle' | 'translating' | 'done' | 'error';

export default function App() {
  const [micStatus, setMicStatus] = useState<MicStatus>('unknown');
  const [lastUri, setLastUri] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>('idle');
  const [result, setResult] = useState<TranslationResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const recorderState = useAudioRecorderState(recorder);
  const player = useAudioPlayer(null);

  async function askForMic() {
    const res = await AudioModule.requestRecordingPermissionsAsync();
    setMicStatus(res.granted ? 'granted' : 'denied');
  }

  async function startRecording() {
    Speech.stop();
    await setAudioModeAsync({ playsInSilentMode: true, allowsRecording: true });
    await recorder.prepareToRecordAsync();
    recorder.record();
  }

  async function stopRecording() {
    await recorder.stop();
    const uri = recorder.uri;
    setLastUri(uri);
    if (uri) await translate(uri);
  }

  async function translate(uri: string) {
    setPhase('translating');
    setError(null);
    setResult(null);
    try {
      const res = await translateSpeech(uri);
      setResult(res);
      setPhase('done');
      await setAudioModeAsync({ playsInSilentMode: true, allowsRecording: false });
      Speech.speak(res.english, { language: 'en-IN' });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong');
      setPhase('error');
    }
  }

  async function playLast() {
    if (!lastUri) return;
    await setAudioModeAsync({ playsInSilentMode: true, allowsRecording: false });
    player.replace({ uri: lastUri });
    player.seekTo(0);
    player.play();
  }

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Maathu</Text>

      {micStatus === 'unknown' && <Button title="Allow microphone" onPress={askForMic} />}
      {micStatus === 'denied' && (
        <Button title="Open Settings to allow mic" onPress={() => Linking.openSettings()} />
      )}

      {micStatus === 'granted' && (
        <Pressable
          onPressIn={startRecording}
          onPressOut={stopRecording}
          disabled={phase === 'translating'}
          style={[styles.talk, recorderState.isRecording && styles.talkActive]}
        >
          <Text style={styles.talkText}>
            {recorderState.isRecording ? 'Listening…' : 'Hold to speak Kannada'}
          </Text>
        </Pressable>
      )}

      {phase === 'translating' && <ActivityIndicator size="large" />}

      {phase === 'done' && result && (
        <View style={styles.card}>
          <Text style={styles.label}>Heard (Kannada)</Text>
          <Text style={styles.kannada}>{result.kannada}</Text>
          <Text style={styles.label}>English</Text>
          <Text style={styles.english}>{result.english}</Text>
          <Text style={styles.timing}>
            {result.timings_ms.transcribe} ms hearing · {result.timings_ms.translate} ms translating
          </Text>
          <Button title="🔊 Speak again" onPress={() => Speech.speak(result.english, { language: 'en-IN' })} />
        </View>
      )}

      {phase === 'error' && <Text style={styles.error}>⚠️ {error}</Text>}

      {lastUri && <Button title="▶ Play my recording" onPress={playLast} />}
      <StatusBar style="auto" />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 16, padding: 24 },
  title: { fontSize: 28, fontWeight: '600' },
  talk: { width: 180, height: 180, borderRadius: 90, backgroundColor: '#ddd', alignItems: 'center', justifyContent: 'center', padding: 16 },
  talkActive: { backgroundColor: '#f28b82' },
  talkText: { fontSize: 16, textAlign: 'center' },
  card: { width: '100%', backgroundColor: '#f4f4f4', borderRadius: 12, padding: 16, gap: 6 },
  label: { fontSize: 12, color: '#666' },
  kannada: { fontSize: 18 },
  english: { fontSize: 20, fontWeight: '600' },
  timing: { fontSize: 11, color: '#888' },
  error: { color: '#b00020', textAlign: 'center' },
});
