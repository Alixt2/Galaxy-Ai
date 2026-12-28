import 'package:flutter/foundation.dart';

class GalaxyConfig {
  static const String apiBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: '',
  );

  static String get baseUrl {
    if (apiBaseUrl.isNotEmpty) {
      return apiBaseUrl;
    }

    return kIsWeb
        ? 'http://127.0.0.1:8000'
        : 'http://172.20.219.127:8000';
  }

  static String get predictUrl => '$baseUrl/predict';

  static String get metricsUrl => '$baseUrl/metrics';
}