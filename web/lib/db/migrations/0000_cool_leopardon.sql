CREATE TABLE `api_keys` (
	`id` integer PRIMARY KEY AUTOINCREMENT NOT NULL,
	`provider` text NOT NULL,
	`encrypted_key_blob` text NOT NULL,
	`label` text NOT NULL,
	`created_at` text NOT NULL,
	`updated_at` text NOT NULL
);
--> statement-breakpoint
CREATE TABLE `audit_events` (
	`event_id` text PRIMARY KEY NOT NULL,
	`conversation_id` text NOT NULL,
	`event_type` text NOT NULL,
	`timestamp` text NOT NULL,
	`payload_json` text NOT NULL
);
--> statement-breakpoint
CREATE INDEX `idx_audit_events_conversation` ON `audit_events` (`conversation_id`,`timestamp`);--> statement-breakpoint
CREATE TABLE `borrower_profiles` (
	`conversation_id` text PRIMARY KEY NOT NULL,
	`borrower_id` text NOT NULL,
	`full_name` text NOT NULL,
	`preferred_language` text,
	`zone` text,
	`dpd` integer,
	`pos` real,
	`tos` real,
	`settlement_floor` real,
	`registered_mobile_last4` text,
	`metadata_json` text NOT NULL,
	`loan_json` text NOT NULL
);
--> statement-breakpoint
CREATE INDEX `idx_borrower_profiles_borrower` ON `borrower_profiles` (`borrower_id`);--> statement-breakpoint
CREATE TABLE `conversation_state` (
	`conversation_id` text PRIMARY KEY NOT NULL,
	`current_state` text DEFAULT 'unrouted' NOT NULL,
	`ladder_json` text,
	`micro_state_json` text,
	`credit_score_disclosed` integer DEFAULT 0 NOT NULL,
	`disposition` text,
	`escalation_reason` text,
	`updated_at` text NOT NULL
);
--> statement-breakpoint
CREATE TABLE `conversation_turns` (
	`id` integer PRIMARY KEY AUTOINCREMENT NOT NULL,
	`conversation_id` text NOT NULL,
	`turn_index` integer NOT NULL,
	`timestamp` text NOT NULL,
	`inbound_type` text NOT NULL,
	`inbound_payload_json` text NOT NULL,
	`state_before` text NOT NULL,
	`state_after` text NOT NULL,
	`micro_state_json` text,
	`classification_json` text,
	`compliance_json` text,
	`tool_calls_json` text,
	`outbound_message` text
);
--> statement-breakpoint
CREATE INDEX `idx_conversation_turns_conversation` ON `conversation_turns` (`conversation_id`,`turn_index`);--> statement-breakpoint
CREATE TABLE `conversations` (
	`conversation_id` text PRIMARY KEY NOT NULL,
	`borrower_id` text NOT NULL,
	`channel` text DEFAULT 'whatsapp' NOT NULL,
	`status` text DEFAULT 'active' NOT NULL,
	`created_at` text NOT NULL,
	`updated_at` text NOT NULL
);
--> statement-breakpoint
CREATE TABLE `execution_traces` (
	`trace_id` text PRIMARY KEY NOT NULL,
	`conversation_id` text NOT NULL,
	`turn_index` integer NOT NULL,
	`started_at` text NOT NULL,
	`completed_at` text
);
--> statement-breakpoint
CREATE INDEX `idx_execution_traces_conversation` ON `execution_traces` (`conversation_id`,`turn_index`);--> statement-breakpoint
CREATE TABLE `payment_commitments` (
	`id` integer PRIMARY KEY AUTOINCREMENT NOT NULL,
	`conversation_id` text NOT NULL,
	`amount` real NOT NULL,
	`due_date` text NOT NULL,
	`status` text DEFAULT 'pending' NOT NULL,
	`payment_received_at` text,
	`created_at` text NOT NULL
);
--> statement-breakpoint
CREATE INDEX `idx_payment_commitments_conversation` ON `payment_commitments` (`conversation_id`);--> statement-breakpoint
CREATE TABLE `scheduled_follow_ups` (
	`id` integer PRIMARY KEY AUTOINCREMENT NOT NULL,
	`conversation_id` text NOT NULL,
	`scheduled_at` text NOT NULL,
	`reason` text NOT NULL,
	`status` text DEFAULT 'pending' NOT NULL,
	`created_at` text NOT NULL
);
--> statement-breakpoint
CREATE INDEX `idx_scheduled_follow_ups_conversation` ON `scheduled_follow_ups` (`conversation_id`);--> statement-breakpoint
CREATE TABLE `trace_steps` (
	`id` integer PRIMARY KEY AUTOINCREMENT NOT NULL,
	`trace_id` text NOT NULL,
	`step_index` integer NOT NULL,
	`name` text NOT NULL,
	`timestamp` text NOT NULL,
	`input_payload_json` text NOT NULL,
	`output_payload_json` text NOT NULL,
	FOREIGN KEY (`trace_id`) REFERENCES `execution_traces`(`trace_id`) ON UPDATE no action ON DELETE cascade
);
--> statement-breakpoint
CREATE INDEX `idx_trace_steps_trace` ON `trace_steps` (`trace_id`,`step_index`);