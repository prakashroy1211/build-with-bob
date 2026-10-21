// Minimal IBM watsonx.ai chat client (no SDK needed).
// Docs: https://cloud.ibm.com/apidocs/watsonx-ai#text-chat
//
// Env:
//   WATSONX_APIKEY      IBM Cloud API key
//   WATSONX_PROJECT_ID  watsonx.ai project id (or WATSONX_SPACE_ID)
//   WATSONX_URL         regional endpoint, default https://us-south.ml.cloud.ibm.com
//   WATSONX_MODEL_ID    any chat model with tool calling, default ibm/granite-4-h-small

const IAM_URL = 'https://iam.cloud.ibm.com/identity/token';
const API_VERSION = '2024-10-08';

export function createWatsonxClient(env = process.env, fetchImpl = globalThis.fetch) {
  const apiKey = env.WATSONX_APIKEY;
  const projectId = env.WATSONX_PROJECT_ID;
  const spaceId = env.WATSONX_SPACE_ID;
  if (!apiKey || !(projectId || spaceId)) return null;
  const baseUrl = (env.WATSONX_URL || 'https://us-south.ml.cloud.ibm.com').replace(/\/$/, '');
  const modelId = env.WATSONX_MODEL_ID || 'ibm/granite-4-h-small';

  let token = null;
  let expiresAt = 0;

  async function getToken() {
    if (token && Date.now() < expiresAt - 60_000) return token;
    const res = await fetchImpl(IAM_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded', Accept: 'application/json' },
      body: new URLSearchParams({ grant_type: 'urn:ibm:params:oauth:grant-type:apikey', apikey: apiKey }).toString(),
    });
    if (!res.ok) throw new Error(`IBM Cloud IAM token request failed (${res.status})`);
    const json = await res.json();
    token = json.access_token;
    expiresAt = Date.now() + (json.expires_in || 3600) * 1000;
    return token;
  }

  async function chat({ messages, tools, maxTokens = 700 }) {
    const body = {
      model_id: modelId,
      messages,
      max_tokens: maxTokens,
      temperature: 0,
      ...(projectId ? { project_id: projectId } : { space_id: spaceId }),
    };
    if (tools?.length) {
      body.tools = tools;
      body.tool_choice_option = 'auto';
    }
    const res = await fetchImpl(`${baseUrl}/ml/v1/text/chat?version=${API_VERSION}`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${await getToken()}`, 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(30_000),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => '');
      throw new Error(`watsonx.ai chat failed (${res.status}): ${text.slice(0, 200)}`);
    }
    const json = await res.json();
    const msg = json.choices?.[0]?.message || {};
    return { content: msg.content || '', tool_calls: msg.tool_calls || [] };
  }

  return { provider: 'watsonx', model: modelId, chat };
}
