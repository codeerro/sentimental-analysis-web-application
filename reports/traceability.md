# Requirements traceability matrix

Generated automatically by the test suite (tests/conftest.py).

| Requirement | Description | Tests | Passed | Status |
|---|---|---|---|---|
| FR-01 | Classify a single review as negative, neutral or positive with class probabilities. | 10 | 10 | PASS |
| FR-02 | Reject invalid input (empty, longer than 5,000 characters, no meaningful words) with a clear message. | 7 | 7 | PASS |
| FR-03 | Flag predictions whose top confidence is below the threshold as Uncertain. | 2 | 2 | PASS |
| FR-04 | Explain each prediction with the words that contributed most. | 15 | 15 | PASS |
| FR-05 | Break a review into sentences/clauses and detect mixed sentiment. | 10 | 10 | PASS |
| FR-06 | Analyse an uploaded CSV in batch, skip empty rows, validate the file, and export results. | 19 | 19 | PASS |
| FR-07 | Evaluate batch predictions against an optional label column (text labels or 1-5 stars). | 7 | 7 | PASS |
| FR-08 | Let users switch between the enhanced and the original model. | 6 | 6 | PASS |
| FR-09 | Show model performance results produced by the training notebook. | 2 | 2 | PASS |
| FR-10 | Verify SHA-256 checksums of model files before loading and refuse tampered files. | 8 | 8 | PASS |
| FR-11 | Log prediction metadata and summarise it on a monitoring page. | 7 | 7 | PASS |
| FR-12 | Provide a command-line interface for prediction, batch analysis, verification and monitoring. | 9 | 9 | PASS |
| NFR-01 | Performance: single-review prediction p95 latency under 50 ms on CPU (model already loaded). | 2 | 2 | PASS |
| NFR-02 | Throughput: 1,000 reviews analysed in batch in under 5 seconds. | 1 | 1 | PASS |
| NFR-03 | Accuracy: enhanced model is at least as accurate as recorded at training time and beats the original. | 9 | 8 | PASS (1 skipped) |
| NFR-04 | Consistency: training and serving apply identical text preprocessing. | 15 | 15 | PASS |
| NFR-05 | Privacy: review text is never written to disk by the monitoring log. | 2 | 2 | PASS |
| NFR-06 | Reliability: invalid files and model problems produce handled errors, not crashes. | 14 | 14 | PASS |
| NFR-07 | Usability: every page loads without errors for both models. | 8 | 8 | PASS |

## Tests per requirement

**FR-01**
- `tests/integration/test_model_pipeline.py::test_enhanced_end_to_end` - passed
- `tests/integration/test_model_pipeline.py::test_both_models_share_one_interface[enhanced]` - passed
- `tests/integration/test_model_pipeline.py::test_both_models_share_one_interface[legacy]` - passed
- `tests/system/test_app_pages.py::test_main_page_predicts_with_each_model[enhanced]` - passed
- `tests/system/test_app_pages.py::test_main_page_predicts_with_each_model[legacy]` - passed
- `tests/system/test_app_pages.py::test_enhanced_model_result_message` - passed
- `tests/system/test_app_pages.py::test_example_review_and_highlight` - passed
- `tests/system/test_cli_process.py::test_predict_process` - passed
- `tests/unit/test_predictor.py::test_predict_returns_label_and_probabilities` - passed
- `tests/unit/test_predictor.py::test_class_order_maps_any_case_to_label_order` - passed

**FR-02**
- `tests/system/test_app_pages.py::test_invalid_input_shows_warning[-Please enter a review]` - passed
- `tests/system/test_app_pages.py::test_invalid_input_shows_warning[the and of-no meaningful words]` - passed
- `tests/unit/test_predictor.py::test_invalid_text_is_rejected[-Please enter]` - passed
- `tests/unit/test_predictor.py::test_invalid_text_is_rejected[   -Please enter]` - passed
- `tests/unit/test_predictor.py::test_invalid_text_is_rejected[None-Please enter]` - passed
- `tests/unit/test_predictor.py::test_invalid_text_is_rejected[bad3-too long]` - passed
- `tests/unit/test_predictor.py::test_text_without_meaningful_words_is_rejected` - passed

**FR-03**
- `tests/system/test_app_pages.py::test_enhanced_model_result_message` - passed
- `tests/unit/test_predictor.py::test_uncertain_flag_follows_threshold` - passed

**FR-04**
- `tests/integration/test_model_pipeline.py::test_enhanced_end_to_end` - passed
- `tests/integration/test_model_pipeline.py::test_highlight_works_for_both_models[enhanced]` - passed
- `tests/integration/test_model_pipeline.py::test_highlight_works_for_both_models[legacy]` - passed
- `tests/system/test_app_pages.py::test_example_review_and_highlight` - passed
- `tests/unit/test_explain.py::test_class_weights_supported_models[clf0]` - passed
- `tests/unit/test_explain.py::test_class_weights_supported_models[clf1]` - passed
- `tests/unit/test_explain.py::test_class_weights_supported_models[clf2]` - passed
- `tests/unit/test_explain.py::test_class_weights_unsupported_model_returns_none` - passed
- `tests/unit/test_explain.py::test_explanation_ranks_sentiment_words` - passed
- `tests/unit/test_explain.py::test_explanation_respects_top_n` - passed
- `tests/unit/test_explain.py::test_unknown_words_give_empty_explanation` - passed
- `tests/unit/test_explain.py::test_explanation_sign_flips_for_other_class` - passed
- `tests/unit/test_explain.py::test_highlight_colours_words_by_direction` - passed
- `tests/unit/test_explain.py::test_highlight_escapes_html` - passed
- `tests/unit/test_explain.py::test_highlight_keeps_unknown_text_plain` - passed

**FR-05**
- `tests/integration/test_model_pipeline.py::test_enhanced_end_to_end` - passed
- `tests/system/test_app_pages.py::test_mixed_review_shows_breakdown` - passed
- `tests/unit/test_sentences.py::test_split_segments[Love it! Best tea ever.-expected0]` - passed
- `tests/unit/test_sentences.py::test_split_segments[Great taste but terrible packaging-expected1]` - passed
- `tests/unit/test_sentences.py::test_split_segments[Strong coffee, however it arrived late-expected2]` - passed
- `tests/unit/test_sentences.py::test_split_segments[Good.-expected3]` - passed
- `tests/unit/test_sentences.py::test_single_statement_has_no_breakdown` - passed
- `tests/unit/test_sentences.py::test_mixed_review_is_detected` - passed
- `tests/unit/test_sentences.py::test_consistent_review_is_not_mixed` - passed
- `tests/unit/test_sentences.py::test_uncertain_segments_do_not_count_as_mixed` - passed

**FR-06**
- `tests/integration/test_cli.py::test_cli_batch` - passed
- `tests/integration/test_model_pipeline.py::test_batch_on_golden_reviews_with_labels` - passed
- `tests/system/test_app_pages.py::test_batch_page_loads` - passed
- `tests/system/test_app_pages.py::test_batch_page_full_flow` - passed
- `tests/system/test_app_pages.py::test_batch_page_rejects_bad_file` - passed
- `tests/system/test_app_pages.py::test_batch_page_needs_text_column` - passed
- `tests/system/test_app_pages.py::test_batch_page_offers_sample_and_uncertain_download` - passed
- `tests/system/test_cli_process.py::test_batch_process_round_trip` - passed
- `tests/unit/test_batch.py::test_read_valid_csv` - passed
- `tests/unit/test_batch.py::test_read_rejects_empty_files[-empty or is not a valid]` - passed
- `tests/unit/test_batch.py::test_read_rejects_empty_files[review\n-no rows]` - passed
- `tests/unit/test_batch.py::test_read_rejects_large_files` - passed
- `tests/unit/test_batch.py::test_read_rejects_too_many_rows` - passed
- `tests/unit/test_batch.py::test_read_falls_back_to_latin1` - passed
- `tests/unit/test_batch.py::test_text_columns_ignores_numbers` - passed
- `tests/unit/test_batch.py::test_analyse_skips_empty_rows_and_summarises` - passed
- `tests/unit/test_batch.py::test_analyse_rejects_missing_or_empty_column` - passed
- `tests/unit/test_batch.py::test_long_texts_are_truncated` - passed
- `tests/unit/test_predictor.py::test_predict_batch_columns_and_shape` - passed

**FR-07**
- `tests/integration/test_cli.py::test_cli_batch` - passed
- `tests/integration/test_model_pipeline.py::test_batch_on_golden_reviews_with_labels` - passed
- `tests/system/test_app_pages.py::test_batch_page_full_flow` - passed
- `tests/unit/test_batch.py::test_analyse_with_label_column_adds_evaluation` - passed
- `tests/unit/test_evaluation.py::test_normalise_text_labels_and_stars` - passed
- `tests/unit/test_evaluation.py::test_evaluate_counts_unlabelled_rows` - passed
- `tests/unit/test_evaluation.py::test_evaluate_without_usable_labels_raises` - passed

**FR-08**
- `tests/integration/test_model_pipeline.py::test_both_models_share_one_interface[enhanced]` - passed
- `tests/integration/test_model_pipeline.py::test_both_models_share_one_interface[legacy]` - passed
- `tests/integration/test_model_pipeline.py::test_highlight_works_for_both_models[enhanced]` - passed
- `tests/integration/test_model_pipeline.py::test_highlight_works_for_both_models[legacy]` - passed
- `tests/system/test_app_pages.py::test_main_page_predicts_with_each_model[enhanced]` - passed
- `tests/system/test_app_pages.py::test_main_page_predicts_with_each_model[legacy]` - passed

**FR-09**
- `tests/integration/test_model_pipeline.py::test_metrics_file_matches_registry_and_test_set` - passed
- `tests/system/test_app_pages.py::test_performance_page_shows_improvement` - passed

**FR-10**
- `tests/system/test_cli_process.py::test_verify_process` - passed
- `tests/unit/test_registry.py::test_sha256_is_stable` - passed
- `tests/unit/test_registry.py::test_shipped_registry_matches_model_files` - passed
- `tests/unit/test_registry.py::test_factory_builds_the_right_wrapper` - passed
- `tests/unit/test_registry.py::test_unknown_model_key` - passed
- `tests/unit/test_registry.py::test_tampered_model_is_refused` - passed
- `tests/unit/test_registry.py::test_missing_model_file_is_reported` - passed
- `tests/unit/test_registry.py::test_write_registry_recomputes_checksums` - passed

**FR-11**
- `tests/integration/test_cli.py::test_cli_monitor` - passed
- `tests/integration/test_model_pipeline.py::test_prediction_logging_round_trip` - passed
- `tests/system/test_app_pages.py::test_monitoring_page_after_predictions` - passed
- `tests/unit/test_monitoring.py::test_log_and_load_single_prediction` - passed
- `tests/unit/test_monitoring.py::test_log_batch_writes_one_row_per_review` - passed
- `tests/unit/test_monitoring.py::test_disabled_logger_writes_nothing` - passed
- `tests/unit/test_monitoring.py::test_summarise` - passed

**FR-12**
- `tests/integration/test_cli.py::test_cli_predict` - passed
- `tests/integration/test_cli.py::test_cli_predict_with_legacy_model` - passed
- `tests/integration/test_cli.py::test_cli_batch` - passed
- `tests/integration/test_cli.py::test_cli_verify_ok` - passed
- `tests/integration/test_cli.py::test_cli_reports_errors_with_exit_codes` - passed
- `tests/integration/test_cli.py::test_cli_monitor` - passed
- `tests/system/test_cli_process.py::test_predict_process` - passed
- `tests/system/test_cli_process.py::test_batch_process_round_trip` - passed
- `tests/system/test_cli_process.py::test_verify_process` - passed

**NFR-01**
- `tests/system/test_performance.py::test_single_prediction_latency_p95` - passed
- `tests/system/test_performance.py::test_model_load_time` - passed

**NFR-02**
- `tests/system/test_performance.py::test_batch_throughput_1000_reviews` - passed

**NFR-03**
- `tests/regression/test_regression.py::test_golden_snapshot_unchanged` - passed
- `tests/regression/test_regression.py::test_golden_accuracy_beats_original` - passed
- `tests/regression/test_regression.py::test_original_defects_are_fixed[Terrible taste, never buying again. Not good.-negative]` - passed
- `tests/regression/test_regression.py::test_original_defects_are_fixed[Absolutely love this coffee, will definitely buy again.-positive]` - passed
- `tests/regression/test_regression.py::test_original_defects_are_fixed[It was okay, nothing special.-neutral]` - passed
- `tests/regression/test_regression.py::test_original_defects_are_fixed[Not bad, but a bit too expensive for the size.-neutral]` - passed
- `tests/regression/test_regression.py::test_original_model_almost_never_predicts_neutral` - passed
- `tests/regression/test_regression.py::test_recorded_training_metrics_show_improvement` - passed
- `tests/regression/test_regression.py::test_accuracy_on_held_out_sample` - skipped

**NFR-04**
- `tests/integration/test_model_pipeline.py::test_deployed_pipeline_cleans_text_itself` - passed
- `tests/regression/test_regression.py::test_original_defects_are_fixed[Terrible taste, never buying again. Not good.-negative]` - passed
- `tests/regression/test_regression.py::test_original_defects_are_fixed[Absolutely love this coffee, will definitely buy again.-positive]` - passed
- `tests/regression/test_regression.py::test_original_defects_are_fixed[It was okay, nothing special.-neutral]` - passed
- `tests/regression/test_regression.py::test_original_defects_are_fixed[Not bad, but a bit too expensive for the size.-neutral]` - passed
- `tests/unit/test_preprocessing.py::test_transformer_cleaning_removes_markup_only` - passed
- `tests/unit/test_preprocessing.py::test_classical_cleaning_lowercases_and_lemmatises` - passed
- `tests/unit/test_preprocessing.py::test_negation_and_contrast_words_are_kept[I don't like it-not]` - passed
- `tests/unit/test_preprocessing.py::test_negation_and_contrast_words_are_kept[no flavour-no]` - passed
- `tests/unit/test_preprocessing.py::test_negation_and_contrast_words_are_kept[never again-never]` - passed
- `tests/unit/test_preprocessing.py::test_negation_and_contrast_words_are_kept[good but small-but]` - passed
- `tests/unit/test_preprocessing.py::test_contractions_become_not` - passed
- `tests/unit/test_preprocessing.py::test_digits_punctuation_and_stopwords_removed` - passed
- `tests/unit/test_preprocessing.py::test_non_string_input_is_handled` - passed
- `tests/unit/test_preprocessing.py::test_text_cleaner_is_a_stateless_pipeline_step` - passed

**NFR-05**
- `tests/integration/test_model_pipeline.py::test_prediction_logging_round_trip` - passed
- `tests/unit/test_monitoring.py::test_review_text_is_never_written` - passed

**NFR-06**
- `tests/integration/test_cli.py::test_cli_reports_errors_with_exit_codes` - passed
- `tests/system/test_app_pages.py::test_batch_page_rejects_bad_file` - passed
- `tests/system/test_app_pages.py::test_batch_page_needs_text_column` - passed
- `tests/unit/test_batch.py::test_read_rejects_empty_files[-empty or is not a valid]` - passed
- `tests/unit/test_batch.py::test_read_rejects_empty_files[review\n-no rows]` - passed
- `tests/unit/test_batch.py::test_read_rejects_large_files` - passed
- `tests/unit/test_batch.py::test_read_rejects_too_many_rows` - passed
- `tests/unit/test_batch.py::test_analyse_rejects_missing_or_empty_column` - passed
- `tests/unit/test_predictor.py::test_invalid_text_is_rejected[-Please enter]` - passed
- `tests/unit/test_predictor.py::test_invalid_text_is_rejected[   -Please enter]` - passed
- `tests/unit/test_predictor.py::test_invalid_text_is_rejected[None-Please enter]` - passed
- `tests/unit/test_predictor.py::test_invalid_text_is_rejected[bad3-too long]` - passed
- `tests/unit/test_registry.py::test_tampered_model_is_refused` - passed
- `tests/unit/test_registry.py::test_missing_model_file_is_reported` - passed

**NFR-07**
- `tests/system/test_app_pages.py::test_main_page_predicts_with_each_model[enhanced]` - passed
- `tests/system/test_app_pages.py::test_main_page_predicts_with_each_model[legacy]` - passed
- `tests/system/test_app_pages.py::test_batch_page_loads` - passed
- `tests/system/test_app_pages.py::test_performance_page_shows_improvement` - passed
- `tests/system/test_app_pages.py::test_monitoring_page_after_predictions` - passed
- `tests/system/test_app_pages.py::test_batch_page_full_flow` - passed
- `tests/system/test_app_pages.py::test_example_review_and_highlight` - passed
- `tests/system/test_app_pages.py::test_batch_page_offers_sample_and_uncertain_download` - passed
