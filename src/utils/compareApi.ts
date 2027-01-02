import axios from 'axios';
import { API_BASE_URL } from './apiBase';
import type {
  CompareBudgetTier,
  CompareCatalogItem,
  CompareResponse,
} from './compare';

const client = axios.create({
  baseURL: API_BASE_URL,
  withCredentials: true,
  // Unknown places trigger live geocoding + web searches on the backend.
  timeout: 90000,
});

export async function fetchCompareCatalog(): Promise<CompareCatalogItem[]> {
  const { data } = await client.get('/api/compare-destinations/catalog');
  return (data?.destinations ?? []) as CompareCatalogItem[];
}

export async function postCompare(input: {
  destinations: string[];
  origin?: string;
  month: number;
  budgetTier: CompareBudgetTier;
}): Promise<CompareResponse> {
  const { data } = await client.post<CompareResponse>('/api/compare-destinations', {
    destinations: input.destinations,
    origin: input.origin || null,
    month: input.month,
    budget_tier: input.budgetTier,
  });
  return data;
}
