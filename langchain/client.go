package langchain

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"sync"

	"github.com/prashantgupta17/nlpromql/llm"
	"github.com/prashantgupta17/nlpromql/prompts"
	"github.com/tmc/langchaingo/llms"
	// Dependencies for specific llms.Model implementations are managed in main.go
)

const (
	defaultMetricSynonymBatchSize = 10
	defaultLabelSynonymBatchSize  = 10
)

// LangChainClient implements the llm.LLMClient interface using LangChainGo.
type LangChainClient struct {
	llmModel llms.Model // Generic LangChainGo LLM model
}

// NewLangChainClient creates a new LangChainClient.
// The specific model (e.g., OpenAI, Anthropic) should be initialized and passed here.
func NewLangChainClient(model llms.Model) *LangChainClient {
	return &LangChainClient{
		llmModel: model,
	}
}

// GetMetricSynonyms gets synonyms for the given metrics from the LLM.
func (c *LangChainClient) GetMetricSynonyms(metricMap map[string]string) (map[string][]string, error) {
	if c.llmModel == nil {
		return nil, errors.New("LangChain LLM model is not initialized")
	}

	if len(metricMap) == 0 {
		return map[string][]string{}, nil
	}

	metricNames := make([]string, 0, len(metricMap))
	for name := range metricMap {
		metricNames = append(metricNames, name)
	}
	sort.Strings(metricNames)

	batchSize := defaultMetricSynonymBatchSize
	if batchSize <= 0 {
		batchSize = len(metricNames)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	result := make(map[string][]string, len(metricMap))
	var resultMu sync.Mutex
	var wg sync.WaitGroup
	errCh := make(chan error, (len(metricNames)+batchSize-1)/batchSize)

	for i := 0; i < len(metricNames); i += batchSize {
		end := i + batchSize
		if end > len(metricNames) {
			end = len(metricNames)
		}
		batchKeys := append([]string(nil), metricNames[i:end]...)

		wg.Add(1)
		go func(keys []string) {
			defer wg.Done()

			select {
			case <-ctx.Done():
				return
			default:
			}

			batchMap := make(map[string]string, len(keys))
			for _, key := range keys {
				batchMap[key] = metricMap[key]
			}

			batchJSON, err := json.MarshalIndent(batchMap, "", "  ")
			if err != nil {
				select {
				case errCh <- fmt.Errorf("error marshalling metric batch: %w", err):
				default:
				}
				cancel()
				return
			}

			prompt := fmt.Sprintf(prompts.MetricSynonymPrompt, string(batchJSON))

			response, err := c.llmModel.Call(ctx, prompt)
			if err != nil {
				select {
				case errCh <- fmt.Errorf("LangChain LLM call failed: %w", err):
				default:
				}
				cancel()
				return
			}

			var batchSynonyms map[string][]string
			if err := json.Unmarshal([]byte(response), &batchSynonyms); err != nil {
				select {
				case errCh <- fmt.Errorf("error unmarshalling LLM response: %w. Raw response: %s", err, response):
				default:
				}
				cancel()
				return
			}

			resultMu.Lock()
			for metric, synonyms := range batchSynonyms {
				result[metric] = synonyms
			}
			resultMu.Unlock()
		}(batchKeys)
	}

	wg.Wait()
	close(errCh)

	if err, ok := <-errCh; ok {
		return nil, err
	}

	return result, nil
}

// GetLabelSynonyms gets synonyms for the given labels from the LLM.
func (c *LangChainClient) GetLabelSynonyms(labelNames []string) (map[string][]string, error) {
	if c.llmModel == nil {
		return nil, errors.New("LangChain LLM model is not initialized")
	}

	if len(labelNames) == 0 {
		return map[string][]string{}, nil
	}

	batchSize := defaultLabelSynonymBatchSize
	if batchSize <= 0 {
		batchSize = len(labelNames)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	result := make(map[string][]string, len(labelNames))
	var resultMu sync.Mutex
	var wg sync.WaitGroup
	errCh := make(chan error, (len(labelNames)+batchSize-1)/batchSize)

	for i := 0; i < len(labelNames); i += batchSize {
		end := i + batchSize
		if end > len(labelNames) {
			end = len(labelNames)
		}
		batchNames := append([]string(nil), labelNames[i:end]...)

		wg.Add(1)
		go func(names []string) {
			defer wg.Done()

			select {
			case <-ctx.Done():
				return
			default:
			}

			batchJSON, err := json.MarshalIndent(names, "", "  ")
			if err != nil {
				select {
				case errCh <- fmt.Errorf("error marshalling label batch: %w", err):
				default:
				}
				cancel()
				return
			}

			prompt := fmt.Sprintf(prompts.LabelSynonymPrompt, string(batchJSON))

			response, err := c.llmModel.Call(ctx, prompt)
			if err != nil {
				select {
				case errCh <- fmt.Errorf("LangChain LLM call failed: %w", err):
				default:
				}
				cancel()
				return
			}

			var batchSynonyms map[string][]string
			if err := json.Unmarshal([]byte(response), &batchSynonyms); err != nil {
				select {
				case errCh <- fmt.Errorf("error unmarshalling LLM response: %w. Raw response: %s", err, response):
				default:
				}
				cancel()
				return
			}

			resultMu.Lock()
			for label, synonyms := range batchSynonyms {
				result[label] = synonyms
			}
			resultMu.Unlock()
		}(batchNames)
	}

	wg.Wait()
	close(errCh)

	if err, ok := <-errCh; ok {
		return nil, err
	}

	return result, nil
}

// ProcessUserQuery processes the user query and returns relevant information.
func (c *LangChainClient) ProcessUserQuery(userQuery string) (map[string]interface{}, error) {
	if c.llmModel == nil {
		return nil, errors.New("LangChain LLM model is not initialized")
	}

	prompt := fmt.Sprintf(prompts.ProcessQueryPrompt, userQuery)

	// Corrected: llms.Call is a method on the model instance: c.llmModel.Call
	response, err := c.llmModel.Call(context.Background(), prompt) // Removed c.llmModel from args
	if err != nil {
		return nil, fmt.Errorf("LangChain LLM call failed: %w", err)
	}

	var result map[string]interface{}
	if err := json.Unmarshal([]byte(response), &result); err != nil {
		return nil, fmt.Errorf("error unmarshalling LLM response: %w. Raw response: %s", err, response)
	}

	return result, nil
}

// GetPromQLFromLLM gets PromQL queries from the LLM based on the user query and relevant context.
func (c *LangChainClient) GetPromQLFromLLM(userQuery string, relevantMetrics llm.RelevantMetricsMap, relevantLabels llm.RelevantLabelsMap, relevantHistory map[string]interface{}) ([]string, error) {
	if c.llmModel == nil {
		return nil, errors.New("LangChain LLM model is not initialized")
	}

	relevantMetricsJSON, err := json.MarshalIndent(relevantMetrics, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("error marshalling relevantMetrics: %w", err)
	}

	relevantLabelsJSON, err := json.MarshalIndent(relevantLabels, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("error marshalling relevantLabels: %w", err)
	}

	relevantHistoryJSON, err := json.MarshalIndent(relevantHistory, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("error marshalling relevantHistory: %w", err)
	}

	// Construct the user prompt part for GetPromQLFromLLM
	// This follows the structure observed in openai/client.go's newFunction
	userPromptForPromQL := fmt.Sprintf("#Relevant Metrics:\n%s\n\n#Relevant Labels:\n%s\n\n#Relevant History:\n%s\n\n#User Query:\n%s",
		string(relevantMetricsJSON),
		string(relevantLabelsJSON),
		string(relevantHistoryJSON),
		userQuery,
	)

	// For LangChainGo, the system prompt is often handled as part of the model's initialization
	// or via specific options in the Call/GenerateContent methods.
	// Here, we'll pass it as part of the prompt itself if using a simple llms.Call.
	// If using a chat model, it would be a SystemChatMessage.
	// This assumes the model can take a combined system + user prompt.
	// A more sophisticated implementation would use llms.GenerateContent with specific message types.

	// According to LangchainGo docs, for models that support SystemPrompt
	// it should be passed as an option if the specific LLM wrapper supports it
	// or as the first message in a chat sequence.
	// For a generic llms.Call, we might prepend it to the user prompt.
	// However, the `prompts.SystemPrompt` is quite large and might be better handled
	// by specific model capabilities (e.g. `llms.WithSystemPrompt` if available or by using `llms.ChatMessage` types).

	// For now, we will use llms.GenerateContent which allows specifying a slice of llms.MessageContent.
	// We will create two messages: one for the system prompt and one for the user prompt.

	messages := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, prompts.SystemPrompt),
		llms.TextParts(llms.ChatMessageTypeHuman, userPromptForPromQL),
	}

	options := []llms.CallOption{} // Add temperature, max tokens etc. here if needed.

	// Using GenerateContent for better control over message types (system vs user)
	// Note: Not all models in LangchainGo might support the System message type in the same way.
	// This part might need adjustment based on the specific llms.Model being used.
	// For example, some models might expect the system prompt as a specific field during initialization or call.
	// Corrected: llms.GenerateContent is a method on the model instance: c.llmModel.GenerateContent
	contentResponse, err := c.llmModel.GenerateContent(context.Background(), messages, options...) // Removed c.llmModel from args
	if err != nil {
		return nil, fmt.Errorf("LangChain LLM GenerateContent call failed: %w", err)
	}

	if len(contentResponse.Choices) == 0 {
		return nil, errors.New("LLM returned no choices")
	}

	response := contentResponse.Choices[0].Content

	var promqlOptions []struct {
		PromQL string  `json:"promql"`
		Score  float64 `json:"score"`
		// metric_label_pairs is ignored for now as we only need PromQL strings
	}

	if err := json.Unmarshal([]byte(response), &promqlOptions); err != nil {
		return nil, fmt.Errorf("error unmarshalling LLM response for PromQL: %w. Raw response: %s", err, response)
	}

	// Sort by score (descending) - already handled by prompt, but good practice
	// The prompt asks the LLM to sort, but we can re-sort if needed.
	// For now, we trust the LLM's sorting based on the prompt.

	var sortedPromqlStrings []string
	for _, option := range promqlOptions {
		sortedPromqlStrings = append(sortedPromqlStrings, option.PromQL)
	}

	return sortedPromqlStrings, nil
}

// Ensure LangChainClient implements the llm.LLMClient interface.
var _ llm.LLMClient = (*LangChainClient)(nil)
