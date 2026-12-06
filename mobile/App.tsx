import { useState } from 'react';
import { StatusBar } from 'expo-status-bar';
import { Button, Linking, StyleSheet, Text, View } from 'react-native';
import { AudioModule } from 'expo-audio';

type MicStatus = 'unknown' | 'granted' | 'denied';

export default function App() {
  const [micStatus, setMicStatus] = useState<MicStatus>('unknown');

  async function askForMic() {
    const result = await AudioModule.requestRecordingPermissionsAsync();
    setMicStatus(result.granted ? 'granted' : 'denied');
  }

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Maathu</Text>
      <Text>Mic: {micStatus}</Text>
      {micStatus === 'denied' ? (
        <Button title="Open Settings to allow mic" onPress={() => Linking.openSettings()} />
      ) : (
        <Button title="Allow microphone" onPress={askForMic} />
      )}
      <StatusBar style="auto" />
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, alignItems: 'center', justifyContent: 'center', gap: 12 },
  title: { fontSize: 28, fontWeight: '600' },
});