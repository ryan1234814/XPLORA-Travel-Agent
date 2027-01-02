import axios from 'axios';
import { API_BASE_URL } from './apiBase';
import type { JournalEntry } from './journal';

const client = axios.create({
  baseURL: API_BASE_URL,
  withCredentials: true,
  timeout: 30000,
});

export interface JournalPayload {
  destination: string;
  country?: string | null;
  start_date?: string | null;
  end_date?: string | null;
  story?: string | null;
  highlights: string[];
  rating?: number | null;
  photo_url?: string | null;
  lat?: number | null;
  lng?: number | null;
}

export async function fetchJournalEntries(): Promise<JournalEntry[]> {
  const { data } = await client.get('/api/journal');
  return (data?.entries ?? []) as JournalEntry[];
}

export async function createJournalEntry(payload: JournalPayload): Promise<JournalEntry> {
  const { data } = await client.post('/api/journal', payload);
  return data.entry as JournalEntry;
}

export async function updateJournalEntry(id: number, payload: JournalPayload): Promise<JournalEntry> {
  const { data } = await client.put(`/api/journal/${id}`, payload);
  return data.entry as JournalEntry;
}

export async function deleteJournalEntry(id: number): Promise<void> {
  await client.delete(`/api/journal/${id}`);
}
