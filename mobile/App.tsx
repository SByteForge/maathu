import { useState } from 'react';
import { StatusBar } from 'expo-status-bar';
import { Button, Linking, Pressable, StyleSheet, Text, View } from 'react-native';
import {
  AudioModule,
  RecordingPresets,          // NEW
  setAudioModeAsync,         // NEW
  useAudioRecorder,          // NEW
  useAudioRecorderState,     // NEW
} from 'expo-audio';

type MicStatus = 'unknown' | 'granted' | 'denied';

export default function App() {
  const [micStatus, setMicStatus] = useState<MicStatus>('unknown');
  const [lastUri, setLastUri] = useState<string | null>(null);   // NEW
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY); // NEW
  const recorderState = useAudioRecorderState(recorder);           // NEW

  async function askForMic() {
    const result = await AudioModule.requestRecordingPermissionsAsync();
    if (result.granted) {
      await setAudioModeAsync({ playsInSilentMode: true, allowsRecording: true }); // NEW
    }
    setMicStatus(result.granted ? 'granted' : 'denied');
  }

  async function startRecording() {   // NEW
    await recorder.prepareToRecordAsync();
    recorder.record();
  }

  async function stopRecording() {    // NEW
    await recorder.stop();
    setLastUri(recorder.uri);
  }

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Maathu</Text>
      <Text>Mic: {micStatus}</Text>

      {micStatus === 'denied' && (
        <Button title="Open Settings to allow mic" onPress={() => Linking.openSettings()} />
      )}
      {micStatus === 'unknown' && <Button title="Allow microphone" onPress={askForMic} />}

      {micStatus === 'granted' && (   // NEW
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