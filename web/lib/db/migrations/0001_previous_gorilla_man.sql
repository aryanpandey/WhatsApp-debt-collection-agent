CREATE TABLE `compliance_examples` (
	`id` integer PRIMARY KEY AUTOINCREMENT NOT NULL,
	`category` text NOT NULL,
	`text` text NOT NULL,
	`embedding_json` text,
	`created_at` text NOT NULL
);
--> statement-breakpoint
CREATE INDEX `idx_compliance_examples_category` ON `compliance_examples` (`category`,`text`);