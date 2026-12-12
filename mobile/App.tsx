import { useState } from 'react';
import { StatusBar } from 'expo-status-bar';
import { Button, Linking, Pressable, StyleSheet, Text, View } from 'react-native';
import {
  AudioModule,
  RecordingPresets,
  setAudioModeAsync,
  useAudioPlayer,
  useAudioRecorder,
  useAudioRecorderState,
} from 'expo-audio';

type MicStatus = 'unknown' | 'granted' | 'denied';

export default function App() {
  const [micStatus, setMicStatus] = useState<MicStatus>('unknown');
  const [lastUri, setLastUri] = useState<string | null>(null);
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const recorderState = useAudioRecorderState(recorder);
  const player = useAudioPlayer(null);

  async function askForMic() {
    const result = await AudioModule.requestRecordingPermissionsAsync();
    setMicStatus(result.granted ? 'granted' : 'denied');
  }

  async function startRecording() {
    await setAudioModeAsync({ playsInSilentMode: true, allowsRecording: true });
    await recorder.prepareToRecordAsync();
    recorder.record();
  }

  async function stopRecording() {
    await recorder.stop();
    setLastUri(recorder.uri);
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
      <Text>Mic: {micStatus}</Text>

      {micStatus === 'denied' && (
        <Button title="Open Settings to allow mic" onPress={() => Linking.openSettings()} />
      )}
      {micStatus === 'unknown' && <Button title="Allow microphone" onPress={askForMic} />}

      {micStatus === 'granted' && (
        <Pressable
          onPressIn={startRecording}
          onPressOut={stopRecording}
          style={[styles.talk, recorderState.isRecording && styles.talkActive]}
        >
          <Text style={styles.talkText}>
            {recorderState.isRecording ? 'Listening…' : 'Hold to talk'}
          </Text>
        </Pressable>
      )}

      {lastUri && <Button title="▶ Play last recording" onPress={playLast} />}
      {lastUri && <Text style={styles.uri}>Saved: {lastUri}</Text>}
      <StatusBar style="auto" />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 12, padding: 24 },
  title: { fontSize: 28, fontWeight: '600' },
  talk: { width: 180, height: 180, borderRadius: 90, backgroundColor: '#ddd', alignItems: 'center', justifyContent: 'center' },
  talkActive: { backgroundColor: '#f28b82' },
  talkText: { fontSize: 18 },
  uri: { fontSize: 11, color: '#666' },
});
