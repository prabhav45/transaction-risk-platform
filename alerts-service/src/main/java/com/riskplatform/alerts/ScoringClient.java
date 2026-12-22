package com.riskplatform.alerts;

import java.net.http.HttpClient;
import java.time.Duration;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

/** Calls the Python scoring API. Fails fast instead of hanging if it is down. */
@Component
public class ScoringClient {

    private final RestClient http;

    public ScoringClient(@Value("${scoring.url}") String baseUrl) {
        HttpClient client = HttpClient.newBuilder()
                // Java tries to upgrade to HTTP/2 by default; uvicorn (the Python
                // server) does not support that, and the request body gets lost.
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(2))
                .build();
        JdkClientHttpRequestFactory factory = new JdkClientHttpRequestFactory(client);
        factory.setReadTimeout(Duration.ofSeconds(5));
        this.http = RestClient.builder().baseUrl(baseUrl).requestFactory(factory).build();
    }

    public ScoreResult score(Payment payment) {
        try {
            ScoreResult result = http.post()
                    .uri("/score")
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(payment)
                    .retrieve()
                    .body(ScoreResult.class);
            if (result == null) {
                throw new ScoringUnavailableException("scoring API returned an empty body", null);
            }
            return result;
        } catch (RestClientException e) {
            throw new ScoringUnavailableException("scoring API failed: " + e.getMessage(), e);
        }
    }

    /** The scoring API could not be reached or answered with an error. */
    public static class ScoringUnavailableException extends RuntimeException {
        public ScoringUnavailableException(String message, Throwable cause) {
            super(message, cause);
        }
    }
}
